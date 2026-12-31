# Copyright (c) 2026 Mario Caballero
# SPDX-License-Identifier: MIT

"""PETSc problems, the solution of a problem on a function space

A problem compiles the element, quadrature, conditions and stabilizations
of a problem on a space into one form, assembles the form into PETSc
matrices and vectors, each pass over its integrals in one compiled call,
and solves the system with a PETSc solver set up from options, linear or
nonlinear. Its data, the source, the values of its conditions and the
previous solution of a transient problem, change in place between solves,
where the form reads them, so that a time loop keeps one problem. Its
stabilizations, whose tangent no data changes, are assembled once, as the
problem is built, and every later assembly starts from them. A moving
boundary, which changes the cells, builds a problem per step instead:
building or solving one frees the PETSc objects of those discarded, which
keeps the memory of the loop bounded. It needs a build of iguana with PETSc.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt
from petsc4py import PETSc

from iguana import cpp as _cpp
from iguana.condition import (LagrangeMultiplierCondition, NeumannCondition,
                              NitscheCondition, PenaltyCondition,
                              SkeletonMultiplierCondition,
                              SkeletonNitscheCondition)
from iguana.element import (ElasticityElement, NavierStokesElement,
                            PoissonElement, StokesElement)
from iguana.evaluation import trace_at_points
from iguana.fspace import FunctionSpace, MixedFunctionSpace
from iguana.patch import PlanarPatch
from iguana.quadrature import QuadratureDomain
from iguana.stabilization import (GhostPenalty, GradDivPenalty,
                                  MixedGhostPenalty, VolumeGhostPenalty)

# The conditions across the faces where the cell weights jump, which take
# the weights and couple the cells on either side
_ACROSS_FACES = (SkeletonNitscheCondition, SkeletonMultiplierCondition)

# The stabilizations across faces, which couple the cells on either side,
# where a grad-div penalty acts on each cell alone
_GHOST_PENALTIES = (GhostPenalty, VolumeGhostPenalty, MixedGhostPenalty)


class _Problem:
    """Problem of an element on a space, its form assembled into PETSc, the
    setup shared by the problems of this module."""

    def __init__(
        self,
        element: PoissonElement | StokesElement | ElasticityElement,
        space: FunctionSpace | MixedFunctionSpace,
        quadrature: QuadratureDomain,
        source: (npt.ArrayLike
                 | Callable[[npt.NDArray[np.float64]], npt.ArrayLike]),
        *,
        cell_weights: npt.ArrayLike | None,
        conditions: Sequence[PenaltyCondition | NitscheCondition
                             | LagrangeMultiplierCondition
                             | NeumannCondition | SkeletonNitscheCondition
                             | SkeletonMultiplierCondition],
        stabilizations: Sequence[GhostPenalty | VolumeGhostPenalty
                                 | MixedGhostPenalty | GradDivPenalty],
        pressure_reference: npt.ArrayLike | None,
        walls: bool,
        fixed: tuple[npt.ArrayLike, npt.ArrayLike] | None,
        reaction: float = 0.,
    ) -> None:
        """Initialize the form and the assembler of the problem, checking
        its terms as the problems document, the element compiled with the
        reaction of a step of backward Euler if it has one."""
        # Before the new system takes its memory
        _free_discarded()

        if not isinstance(element, (PoissonElement, StokesElement,
                                    NavierStokesElement, ElasticityElement)):
            raise TypeError('the element must be a Poisson, a Stokes, a '
                            'Navier-Stokes or an elasticity element')

        if not isinstance(space, (FunctionSpace, MixedFunctionSpace)):
            raise TypeError('the space must be a function space or a mixed '
                            'space')

        # A coefficient per unknown of the element, the components of one
        # field or a field each
        if not space._holds_unknowns(element._num_unknowns):
            raise ValueError('the space must give each unknown of the '
                             'element a component of one field or a field '
                             'of its own')

        # Its local matrices read the components of one field
        if (isinstance(element, ElasticityElement)
                and isinstance(space, MixedFunctionSpace)):
            raise ValueError('a solid takes the components of one field')

        # The Galerkin forms alone read a velocity mapped by Piola
        if (isinstance(space, MixedFunctionSpace) and space.piola
                and not _galerkin(element)):
            raise ValueError('a velocity mapped by Piola needs the Galerkin '
                             'Stokes or Navier-Stokes element')

        # Boundaries and faces lie in the plane, and so do the problems so far
        patch = space.patch

        if not isinstance(patch, PlanarPatch):
            raise TypeError('the space must lie on a planar patch')

        if not isinstance(quadrature, QuadratureDomain):
            raise TypeError('the quadrature must be a domain quadrature')

        # The system numbers the cells as the elements of the patch, which
        # another patch or another grid would not
        if quadrature.patch is not patch or quadrature.grid != patch.grid:
            raise ValueError('the quadrature must lie on the elements of the '
                             'patch of the space')

        conditions = list(conditions)
        stabilizations = list(stabilizations)
        _check_terms(element, patch, conditions, stabilizations)

        on_faces = any(isinstance(condition, _ACROSS_FACES)
                       for condition in conditions)

        # A column per component of the source, contiguous, as the form
        # reads each where it lies
        self._quadrature = quadrature
        self._source_shape = element._source_shape
        self._source = np.empty((quadrature.num_points,
                                 math.prod(self._source_shape)), order='F')
        self.source = source
        self._cell_weights = _cell_weights(quadrature, cell_weights, on_faces)

        # The form reads the data where it lies, so a source or values set
        # later reach it without building it again
        self._form = patch._cpp_class('Form2d')()
        self._element = (element._cpp_element(patch, reaction) if reaction
                         else element._cpp_element(patch))
        self._form.add_domain_integral(self._element, quadrature._cpp_object,
                                       self._source, self._cell_weights)

        for condition in conditions:
            if isinstance(condition, _ACROSS_FACES):
                condition._add_to(self._form, self._cell_weights)
            else:
                condition._add_to(self._form)

        # The stabilizations are linear and read no data, so that their
        # tangent, the same at every assembly, takes a form of its own,
        # assembled once below
        stabilization_form = patch._cpp_class('Form2d')()

        for stabilization in stabilizations:
            stabilization._add_to(stabilization_form)

        # Terms across faces couple the cells on either side, and the
        # multipliers follow the degrees of freedom of the space, condition
        # after condition, each compiled one in turn, those across faces
        # last
        couple_faces = on_faces or any(
            isinstance(stabilization, _GHOST_PENALTIES)
            for stabilization in stabilizations)
        boundary = [condition for condition in conditions
                    if isinstance(condition, LagrangeMultiplierCondition)]
        faces = [condition for condition in conditions
                 if isinstance(condition, SkeletonMultiplierCondition)]
        self._multipliers = boundary + faces
        compiled = [[compiled for condition in kind
                     for compiled in condition._cpp_conditions]
                    for kind in (boundary, faces)]
        self._assembler = patch._cpp_class('Assembler2d')(
            space._cpp_object, patch._cpp_object, couple_faces, *compiled)
        self._tangent = self._assembler.tangent
        self._mass = self._assembler.mass
        self._residual = self._assembler.residual

        # The solution has a coefficient per degree of freedom and
        # component, field after field on a mixed space, and then one per
        # multiplier
        self._space = space
        self._x = self._residual.duplicate()
        self._num_entries = (self._x.getSize()
                             - sum(condition.num_multipliers
                                   for kind in compiled
                                   for condition in kind))

        self._held = _held(element, space, pressure_reference, walls, fixed,
                           self._num_entries)

        # The fixed entries come first, before the walls and a pinned
        # pressure
        self._num_fixed = 0 if fixed is None else np.size(fixed[0])

        # The tangent of the stabilizations at zero coefficients, which the
        # assembler keeps and starts every assembly of the tangent from,
        # their residual being its product with the coefficients
        if stabilizations:
            self._x.zeroEntries()
            self._tangent.zeroEntries()
            stabilization_form.assemble_tangent(self._assembler, self._x)
            self._assembler.keep_tangent()

    @property
    def source(self) -> npt.NDArray[np.float64]:
        """Source at each point of the quadrature, of shape `(num_points,)`
        for the Poisson element and `(num_points, 2)` for the others. It is
        set as at initialization, by its values or by a function of the
        positions of the points."""
        return self._source.reshape(-1, *self._source_shape).copy()

    @source.setter
    def source(
        self,
        source: (npt.ArrayLike
                 | Callable[[npt.NDArray[np.float64]], npt.ArrayLike]),
    ) -> None:
        if callable(source):
            source = source(self._quadrature.positions)

        source = np.asarray(source, dtype=np.float64)

        if source.shape != (self._quadrature.num_points,
                            *self._source_shape):
            raise ValueError('the source must give each point the values the '
                             'element takes')

        # In place, where the form reads it
        self._source[...] = source.reshape(len(self._source), -1)

    @property
    def fixed_values(self) -> npt.NDArray[np.float64]:
        """Values at which the fixed entries are held, in the order they
        were given, of shape `(num_fixed,)`. Set, they change the values
        the next solves hold, such as the inflow of a channel over time,
        the entries staying the same."""
        return self._held[1][:self._num_fixed].copy()

    @fixed_values.setter
    def fixed_values(self, values: npt.ArrayLike) -> None:
        values = np.asarray(values, dtype=np.float64)

        if values.shape != (self._num_fixed,):
            raise ValueError('the fixed values must be one per fixed entry')

        # In place, where the solves read them
        self._held[1][:self._num_fixed] = values

    def _solution(
        self,
        entries: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64] | tuple[npt.NDArray[np.float64], ...]:
        """Coefficients of the space from the entries of a solution, whose
        multipliers each condition imposing values through them takes."""
        offset = self._num_entries

        for condition in self._multipliers:
            condition._coefficients = []

            for compiled in condition._cpp_conditions:
                count = compiled.num_multipliers
                condition._coefficients.append(
                    entries[offset:offset + count].copy())
                offset += count

        return self._space._coefficients(entries[:self._num_entries])


class LinearProblem(_Problem):
    """Linear problem of an element on a space, assembled into PETSc and
    solved by a PETSc linear solver."""

    def __init__(
        self,
        element: PoissonElement | StokesElement | ElasticityElement,
        space: FunctionSpace | MixedFunctionSpace,
        quadrature: QuadratureDomain,
        source: (npt.ArrayLike
                 | Callable[[npt.NDArray[np.float64]], npt.ArrayLike]),
        *,
        petsc_options_prefix: str,
        cell_weights: npt.ArrayLike | None = None,
        conditions: Sequence[PenaltyCondition | NitscheCondition
                             | LagrangeMultiplierCondition
                             | NeumannCondition
                             | SkeletonNitscheCondition
                             | SkeletonMultiplierCondition] = (),
        stabilizations: Sequence[GhostPenalty | VolumeGhostPenalty
                                 | MixedGhostPenalty
                                 | GradDivPenalty] = (),
        step: float | None = None,
        pressure_reference: npt.ArrayLike | None = None,
        walls: bool = False,
        fixed: tuple[npt.ArrayLike, npt.ArrayLike] | None = None,
        petsc_options: dict[str, object] | None = None,
    ) -> None:
        """Initialize the problem of an element on a space.

        The solution solves K u = F, with the stiffness K and load F
        assembled over the quadrature, along the boundaries of the
        conditions and across the faces of the stabilizations. Given a time
        step, each solve takes one step of backward Euler of the transient
        problem instead, from the previous solution u_p: K becomes
        K + M / step and F becomes F + M u_p / step, with the mass M of the
        element weighted by the cells like its other terms.

        Lagrange multiplier conditions add their multipliers λ to the
        unknowns, a saddle point [K Bᵀ; B 0] [u; λ] = [F; G] that the
        default factorization solves. A time step leaves their equations
        B u = G as they are, as the multipliers carry no mass.

        Entries of the solution can be held at given values, as a strong
        condition on the degrees of freedom of the functions along a side
        of the patch: after each assembly their rows become those of the
        identity and their columns move to the right-hand side. With the
        velocity of a fluid imposed on the whole boundary, the pressure is
        only determined up to a constant, which a pressure reference fixes
        the same way: the pressure of the function whose control point lies
        nearest the reference is held at zero. Any point serves, the
        constant being the same everywhere.

        Fixed walls may hold a fluid on a space of a field per component
        along the whole boundary of the patch: every velocity function that
        does not vanish there is held at zero. A velocity mapped by Piola on
        the map of a disk needs them, as only so does its viscous energy
        stay finite at the corners of the square. On a divergence-conforming
        space, every divergence then vanishes at those corners, where the
        pressure functions of the corners alone do not, so they are held at
        zero too. On another space, such as a Taylor-Hood space, the
        divergences do not vanish there and every pressure function stays
        free. A pressure reference still fixes the constant.

        Args:
            element: The element stating the problem, a Poisson, a Stokes
                or an elasticity element, the last under small displacements.
            space: The space of the solution, on a planar patch: a function
                space with a component per unknown of the element, or a
                mixed space with a field of one component each, such as
                the divergence-conforming space of the Galerkin Stokes
                element.
            quadrature: A quadrature over the elements of the patch of the
                space, on its grid.
            source: The source at each point of the quadrature, in its
                order, one value per point for the Poisson element and the
                two components of the body force for the others, or
                a function that takes their positions, of shape
                `(num_points, 2)`, and returns those values.
            petsc_options_prefix: The prefix of the options of the PETSc
                solver, unique to the problem, such as `'poisson_'`.
            cell_weights: The weight of the test functions of the element on
                each cell, in the order of the elements of the patch, such as
                the volume fractions of the generalized shifted boundary
                method. Cells of weight zero add nothing. Without them, every
                cell weighs one.
            conditions: Conditions on traces of the element along
                boundaries in the patch of the space, penalties, Nitsche or
                Lagrange multiplier conditions imposing values, or Neumann
                conditions loading fluxes, or Nitsche or multiplier
                conditions on the faces where the cell weights jump, which
                need them.
            stabilizations: Ghost penalties on traces of the element across
                the faces of the cells of the patch of the space, which need
                an affine map or that of a disk. They extend the field beyond
                the physical domain, as a space keeping the functions of
                every cell needs, the velocity and the pressure of a fluid
                each by its own, or the pressure of a divergence-conforming
                space by a mixed ghost penalty instead. Or a grad-div
                penalty on the velocity of a fluid over every cell, such as
                that of a Taylor-Hood space.
            step: The time step of backward Euler, positive. Without it, the
                problem is steady.
            pressure_reference: The point near which the pressure is zero,
                of shape `(2,)`, for an element with a pressure. Without it,
                nothing fixes the constant pressure.
            walls: Whether fixed walls hold the velocity of a fluid on a
                space of a field per component along the whole boundary of
                the patch, with the pressure at its corners on a
                divergence-conforming space.
            fixed: The entries of the solution held at values, as a pair of
                their indices and their values, each of shape
                `(num_fixed,)`. An entry is a degree of freedom times the
                block size plus its component on a function space, and a
                degree of freedom of a field from the offset of the field
                on a mixed space, their values changing between solves
                through `fixed_values`. Without them, no entry is held.
            petsc_options: Options of the PETSc linear solver, such as
                `{'ksp_type': 'gmres', 'pc_type': 'ilu'}`. Without them, the
                solver factorizes the system, with MUMPS when PETSc has it.

        Raises:
            TypeError: If the element is not a Poisson, a Stokes or an
                elasticity element, such as a Navier-Stokes element, which
                needs a nonlinear problem, if the space is neither a
                function space nor a mixed space on a planar patch, if the
                quadrature is not a domain quadrature, if a condition is
                neither a penalty, a Nitsche, a Lagrange multiplier, a
                Neumann, a skeleton Nitsche nor a skeleton multiplier
                condition, or if a stabilization is neither a ghost nor a
                grad-div penalty.
            ValueError: If the space does not give each unknown of the
                element a component of one field or a field of its own, or
                is a mixed space for an elasticity element, if
                the quadrature, the boundary of a condition or
                the cells of a stabilization do not lie on the elements of
                the patch of the space, if a condition or a stabilization
                acts on a trace of another element, if the source does not
                give each point the values the element takes, if the cell
                weights are not one per cell, if a condition across faces
                is given without them, if the time step is not
                positive or is given with a skeleton Nitsche condition
                shifted with the equation, if a pressure reference is
                given for an element without a pressure or is not a point of
                the plane, if the fixed entries are not a pair of indices
                inside the system and one value each, if walls are given
                without a fluid on a space of a field per component, if an
                entry is held twice, or if a `GhostPenalty` is given on a
                patch whose map is neither
                affine nor that of a disk, or a `MixedGhostPenalty` on a
                patch whose map is not affine with a diagonal linear part,
                nor for a velocity mapped by Piola affine or that of a disk,
                or on a space that repeats an interior knot or without a
                field for each component of the velocity and one for the
                pressure, or if a space whose velocity Piola maps is given
                with an element other than the Galerkin Stokes or
                Navier-Stokes one, with a `VolumeGhostPenalty` on a patch
                whose map is neither affine nor that of a disk, or with a
                condition shifted with the equation.
        """
        # Taken at rest, where its convection vanishes
        if isinstance(element, NavierStokesElement):
            raise TypeError('a Navier-Stokes element needs a nonlinear '
                            'problem')

        conditions = list(conditions)
        super().__init__(element, space, quadrature, source,
                         cell_weights=cell_weights, conditions=conditions,
                         stabilizations=stabilizations,
                         pressure_reference=pressure_reference, walls=walls,
                         fixed=fixed)

        if step is not None and not step > 0.:
            raise ValueError('the time step must be positive')

        # A shift rewritten with the equation holds −Δu = f, which a time
        # step changes
        if step is not None and any(
                isinstance(condition, SkeletonNitscheCondition)
                and condition._source is not None
                for condition in conditions):
            raise ValueError('a condition shifted with the equation needs a '
                             'steady problem')

        self._step = None if step is None else float(step)

        # The time derivative is weighted by the cells like the other terms
        if self._step is not None:
            self._form.add_mass_integral(self._element,
                                         quadrature._cpp_object,
                                         self._cell_weights)

        # A steady system is the stiffness and load themselves, a transient
        # one their sums with the mass, on the pattern of the stiffness
        if self._step is None:
            self._A = self._tangent
            self._b = self._residual
            self._previous = None
        else:
            self._A = self._tangent.duplicate()
            self._b = self._residual.duplicate()
            self._previous = self._residual.duplicate()
            self._previous.zeroEntries()

        self._solver = _linear_solver(self._A, petsc_options_prefix,
                                      petsc_options)

    @property
    def A(self) -> PETSc.Mat:
        """The operator of the system, the stiffness of a steady problem."""
        return self._A

    @property
    def b(self) -> PETSc.Vec:
        """The right-hand side of the system, the load of a steady
        problem."""
        return self._b

    @property
    def solver(self) -> PETSc.KSP:
        """The PETSc linear solver of the system."""
        return self._solver

    @property
    def previous(
        self,
    ) -> npt.NDArray[np.float64] | tuple[npt.NDArray[np.float64], ...] | None:
        """Coefficients of each degree of freedom at the previous time, of
        shape `(num_dofs,)`, or `(num_dofs, block_size)` for a space of
        several components, or those of each field of a mixed space, zero
        at first, from which a transient problem takes its next step. A
        steady problem has none. On a space that keeps the functions of
        every cell, as the generalized shifted boundary method does, the
        degrees of freedom stay the same however the boundary moves."""
        if self._previous is None:
            return None

        entries = self._previous.getArray()

        return self._space._coefficients(entries[:self._num_entries])

    @previous.setter
    def previous(
        self,
        previous: npt.ArrayLike | Sequence[npt.ArrayLike],
    ) -> None:
        if self._previous is None:
            raise ValueError('a steady problem has no previous solution')

        # The multipliers carry no mass, so theirs stay zero
        entries = np.zeros(self._previous.getSize())
        entries[:self._num_entries] = self._space._entries(previous)
        self._previous.setArray(entries)

    def solve(
        self,
    ) -> npt.NDArray[np.float64] | tuple[npt.NDArray[np.float64], ...]:
        """Assemble the system with the current data and solve it.

        Returns:
            The coefficients of each degree of freedom, of shape
            `(num_dofs,)`, or `(num_dofs, block_size)` for a space of
            several components, the velocity and the pressure of a Stokes
            element in that order. On a mixed space, a tuple of those of
            each field, in its order. The multipliers of the conditions
            imposing values through them are read from the conditions.

        Raises:
            RuntimeError: If the linear solver does not converge.
        """
        # Before factorizing, so as not to hold the factors of a problem this
        # one replaced at the same time
        _free_discarded()

        # Anew from the current data and the stabilizations, each pass over
        # every integral in one call. At zero coefficients the tangent is the
        # stiffness K and the residual K 0 - F, so that its negative is the
        # load
        self._x.zeroEntries()
        self._assembler.start_tangent()
        self._form.assemble_tangent(self._assembler, self._x)
        self._assembler.start_residual(self._x)
        self._form.assemble_residual(self._assembler, self._x)
        self._residual.scale(-1.)

        # Backward Euler: (K + M / step) u = F + M u_p / step
        if self._step is not None:
            self._mass.zeroEntries()
            self._form.assemble_mass(self._assembler)
            same = PETSc.Mat.Structure.SAME_NONZERO_PATTERN
            self._tangent.copy(self._A, same)
            self._A.axpy(1. / self._step, self._mass, same)
            self._mass.mult(self._previous, self._b)
            self._b.aypx(1. / self._step, self._residual)

        # The held entries at their values, left out of the other equations,
        # whose right-hand sides take their columns
        entries, values = self._held

        if entries.size:
            self._x.setValues(entries, values)
            self._x.assemble()
            self._A.zeroRowsColumns(entries, diag=1., x=self._x, b=self._b)

        self._solver.solve(self._b, self._x)

        if self._solver.getConvergedReason() < 0:
            raise RuntimeError('the linear solver did not converge')

        return self._solution(self._x.getArray())


class NonlinearProblem(_Problem):
    """Nonlinear problem of an element on a space, assembled into PETSc and
    solved by Newton's method in a PETSc nonlinear solver."""

    def __init__(
        self,
        element: (PoissonElement | StokesElement | NavierStokesElement
                  | ElasticityElement),
        space: FunctionSpace | MixedFunctionSpace,
        quadrature: QuadratureDomain,
        source: (npt.ArrayLike
                 | Callable[[npt.NDArray[np.float64]], npt.ArrayLike]),
        *,
        petsc_options_prefix: str,
        cell_weights: npt.ArrayLike | None = None,
        conditions: Sequence[PenaltyCondition | NitscheCondition
                             | LagrangeMultiplierCondition
                             | NeumannCondition
                             | SkeletonNitscheCondition
                             | SkeletonMultiplierCondition] = (),
        stabilizations: Sequence[GhostPenalty | VolumeGhostPenalty
                                 | MixedGhostPenalty
                                 | GradDivPenalty] = (),
        step: float | None = None,
        pressure_reference: npt.ArrayLike | None = None,
        walls: bool = False,
        fixed: tuple[npt.ArrayLike, npt.ArrayLike] | None = None,
        petsc_options: dict[str, object] | None = None,
    ) -> None:
        """Initialize the problem of an element on a space.

        The solution solves R(u) = 0, with the residual R assembled over the
        quadrature, along the boundaries of the conditions and across the
        faces of the stabilizations. Each Newton step solves J du = -R(u)
        with the tangent J, the derivative of R, both taken at the current
        coefficients. A linear problem has the residual K u - F, which one
        step solves.

        A solid is solved under large displacements, and its values imposed
        by penalties or Lagrange multipliers, as the traction of a Nitsche
        condition is that of small displacements. Multipliers impose them on
        the reference configuration, where they are the traction of the
        first Piola-Kirchhoff stress with its sign changed.

        Given a time step, each solve takes one step of backward Euler of a
        Navier-Stokes element from the previous solution u_p: the element
        adds u / step to its momentum equation, its stabilization included,
        and each solve adds u_p / step to the body force, so that the
        residual holds (u − u_p) / step, as the mass of a linear problem
        does. A step of 2 Δt / 3 from (4 uⁿ − uⁿ⁻¹) / 3 is a step of BDF2.

        Entries are held at values, walls hold a fluid, and a pressure
        reference fixes the constant pressure, as for a linear problem: the
        held entries stay
        at their values, their residuals the distances from them and their
        rows and columns of the tangent those of the identity.

        Args:
            element: The element stating the problem, a Poisson, a
                Stokes, a Navier-Stokes or an elasticity element, the last
                under large displacements.
            space: The space of the solution, on a planar patch, as for a
                linear problem.
            quadrature: A quadrature over the elements of the patch of the
                space, on its grid.
            source: The source at each point of the quadrature, in its
                order, one value per point for the Poisson element and the
                two components of the body force for the others, or
                a function that takes their positions, of shape
                `(num_points, 2)`, and returns those values.
            petsc_options_prefix: The prefix of the options of the PETSc
                solver, unique to the problem, such as `'navier_stokes_'`.
            cell_weights: The weight of the test functions of the element on
                each cell, in the order of the elements of the patch, as for
                a linear problem. Without them, every cell weighs one.
            conditions: Conditions on traces of the element along
                boundaries in the patch of the space, or on the faces where
                the cell weights jump, as for a linear problem.
            stabilizations: Ghost penalties on traces of the element across
                the faces of the cells of the patch of the space, or a
                grad-div penalty on the velocity of a fluid over every cell,
                as for a linear problem.
            step: The time step of backward Euler, positive, for a
                Navier-Stokes element. Without it, the problem is steady.
            pressure_reference: The point near which the pressure is zero,
                of shape `(2,)`, for an element with a pressure. Without it,
                nothing fixes the constant pressure.
            walls: Whether fixed walls hold the velocity of a fluid, as for
                a linear problem.
            fixed: The entries of the solution held at values, as a pair of
                their indices and their values, as for a linear problem.
                Without them, no entry is held.
            petsc_options: Options of the PETSc nonlinear solver and of its
                linear solver, such as `{'snes_rtol': 1e-10, 'ksp_type':
                'gmres', 'pc_type': 'ilu'}`. Without them, Newton's method
                with a backtracking line search factorizes each tangent,
                with MUMPS when PETSc has it.

        Raises:
            TypeError: If the element is not a Poisson, a Stokes, a
                Navier-Stokes or an elasticity element, if a time step is
                given for another element than a Navier-Stokes one, if the
                space is neither a function space nor a mixed space on a
                planar patch, if the quadrature is not a domain quadrature,
                if a condition is neither a penalty, a Nitsche, a Lagrange
                multiplier, a Neumann, a skeleton Nitsche nor a skeleton
                multiplier condition, or if a stabilization is neither a
                ghost nor a grad-div penalty.
            ValueError: If the space does not give each unknown of the
                element a component of one field or a field of its own, or
                is a mixed space for an elasticity element, if a
                Nitsche condition acts on the displacement of a solid, if
                the quadrature, the boundary of a condition or the cells of
                a stabilization do not lie on the elements of the patch of
                the space, if a condition or a stabilization acts on a
                trace of another element, if the source does not give each
                point the values the element takes, if the cell weights are
                not one per cell, if a condition across faces is given
                without them, if the time step is not positive, if a
                pressure reference is given for an element without a
                pressure or is not a point of the plane, if the fixed
                entries are not a pair of indices inside the system and one
                value each, if walls are given without a fluid on a space
                of a field per component, if an entry is held twice, or
                if a `GhostPenalty` is given on a patch whose map is neither
                affine nor that of a disk, or a
                `MixedGhostPenalty` on a patch whose map is not affine with a
                diagonal linear part, nor for a velocity mapped by Piola
                affine or that of a disk, or on a space that repeats an
                interior knot or without a field for each component of the
                velocity and one for the pressure, or if a space whose
                velocity Piola maps is given with an element other than the
                Galerkin Stokes or Navier-Stokes one, with a
                `VolumeGhostPenalty` on a patch whose map is neither affine
                nor that of a disk, or with a condition shifted with the
                equation.
        """
        conditions = list(conditions)

        # Only the element of a fluid takes a step as its reaction; a solid
        # would need a scheme of the second order
        if step is not None:
            if not isinstance(element, NavierStokesElement):
                raise TypeError('only a Navier-Stokes element steps in time '
                                'in a nonlinear problem so far')

            if not step > 0.:
                raise ValueError('the time step must be positive')

        self._step = None if step is None else float(step)

        # A flux is linear in the coefficients, so the traction of a solid is
        # that of small displacements
        if isinstance(element, ElasticityElement) and any(
                isinstance(condition, (NitscheCondition,
                                       SkeletonNitscheCondition))
                for condition in conditions):
            raise ValueError('a nonlinear problem of a solid takes no Nitsche '
                             'condition')

        super().__init__(element, space, quadrature, source,
                         cell_weights=cell_weights, conditions=conditions,
                         stabilizations=stabilizations,
                         pressure_reference=pressure_reference, walls=walls,
                         fixed=fixed,
                         reaction=0. if step is None else 1. / step)

        # The velocity of the previous solution, zero at first, which each
        # solve of a step evaluates at the points of the quadrature
        self._velocity = element.u
        self._previous = (None if step is None
                          else np.zeros(self._num_entries))

        # The first solve starts from zero, and each later one from the
        # solution before, so that a parameter may be continued
        self._x.zeroEntries()
        self._b = self._residual.duplicate()
        self._solver = _nonlinear_solver(self, petsc_options_prefix,
                                         petsc_options)

    @property
    def A(self) -> PETSc.Mat:
        """The tangent of the residual, at the last coefficients at which
        the solver took it."""
        return self._tangent

    @property
    def b(self) -> PETSc.Vec:
        """The residual of the solver, at the last coefficients at which it
        took it."""
        return self._b

    @property
    def solver(self) -> PETSc.SNES:
        """The PETSc nonlinear solver of the problem."""
        return self._solver

    @property
    def source(self) -> npt.NDArray[np.float64]:
        """Source at each point of the quadrature, as for a linear problem.
        With a time step, the body force alone, to which each solve adds
        the term of the previous velocity."""
        return self._force.reshape(-1, *self._source_shape).copy()

    @source.setter
    def source(
        self,
        source: (npt.ArrayLike
                 | Callable[[npt.NDArray[np.float64]], npt.ArrayLike]),
    ) -> None:
        _Problem.source.fset(self, source)
        self._force = self._source.copy()

    @property
    def previous(
        self,
    ) -> npt.NDArray[np.float64] | tuple[npt.NDArray[np.float64], ...] | None:
        """Coefficients of each degree of freedom at the previous time, as
        for a linear problem, zero at first, from which a step of a
        Navier-Stokes element starts. A steady problem has none."""
        if self._previous is None:
            return None

        return self._space._coefficients(self._previous.copy())

    @previous.setter
    def previous(
        self,
        previous: npt.ArrayLike | Sequence[npt.ArrayLike],
    ) -> None:
        if self._previous is None:
            raise ValueError('a steady problem has no previous solution')

        self._previous[...] = self._space._entries(previous)

    @property
    def guess(
        self,
    ) -> npt.NDArray[np.float64] | tuple[npt.NDArray[np.float64], ...]:
        """Coefficients of each degree of freedom from which the next solve
        starts, shaped as the solution: zero at first, then the last
        solution, or the last iterate of a solve that did not converge. The
        held entries start from their values whatever their guess, and the
        multipliers from where the last solve left them."""
        entries = self._x.getArray()

        return self._space._coefficients(entries[:self._num_entries])

    @guess.setter
    def guess(
        self,
        guess: npt.ArrayLike | Sequence[npt.ArrayLike],
    ) -> None:
        entries = self._x.getArray().copy()
        entries[:self._num_entries] = self._space._entries(guess)
        self._x.setArray(entries)

    def solve(
        self,
    ) -> npt.NDArray[np.float64] | tuple[npt.NDArray[np.float64], ...]:
        """Solve the problem with the current data, from the guess.

        Returns:
            The coefficients of each degree of freedom, shaped as those of
            a linear problem, the multipliers read from the conditions as
            there.

        Raises:
            RuntimeError: If the nonlinear solver does not converge.
        """
        # Before factorizing, so as not to hold the factors of a problem this
        # one replaced at the same time
        _free_discarded()

        # f + u_p / step at the points, in place, where the form reads it
        if self._step is not None:
            velocity = trace_at_points(
                self._velocity, self._space,
                self._space._coefficients(self._previous),
                self._quadrature.positions)
            self._source[...] = self._force + velocity / self._step

        # At their values from the start, so that the steps keep them there,
        # their rows and columns of the tangent leaving them out of the other
        # equations
        entries, values = self._held

        if entries.size:
            self._x.setValues(entries, values)
            self._x.assemble()

        self._solver.solve(None, self._x)

        if self._solver.getConvergedReason() < 0:
            raise RuntimeError('the nonlinear solver did not converge')

        return self._solution(self._x.getArray())


def _check_terms(
    element: PoissonElement | StokesElement | ElasticityElement,
    patch: PlanarPatch,
    conditions: list[PenaltyCondition | NitscheCondition
                     | LagrangeMultiplierCondition | NeumannCondition
                     | SkeletonNitscheCondition
                     | SkeletonMultiplierCondition],
    stabilizations: list[GhostPenalty | VolumeGhostPenalty
                         | MixedGhostPenalty | GradDivPenalty],
) -> None:
    """Check that the conditions and stabilizations of a problem are of the
    kinds it assembles, act on traces of its element and lie on the patch of
    its space."""
    # The pressure of a fluid has a ghost penalty, but no condition
    traces = ((type(element).U, type(element).P)
              if isinstance(element, (StokesElement, NavierStokesElement))
              else type(element).U)

    for condition in conditions:
        if not isinstance(condition, (PenaltyCondition, NitscheCondition,
                                      LagrangeMultiplierCondition,
                                      NeumannCondition, *_ACROSS_FACES)):
            raise TypeError('the conditions must be penalty, Nitsche, '
                            'Lagrange multiplier, Neumann, skeleton '
                            'Nitsche or skeleton multiplier conditions')

        if not isinstance(condition.trace, type(element).U):
            raise ValueError('the trace of a condition must be one of the '
                             'element')

        if isinstance(condition, _ACROSS_FACES):
            if condition.patch is not patch:
                raise ValueError('the faces of a condition must lie on the '
                                 'patch of the space')
        elif condition.quadrature.patch is not patch:
            raise ValueError('the boundary of a condition must lie on the '
                             'patch of the space')

    for stabilization in stabilizations:
        if not isinstance(stabilization, (*_GHOST_PENALTIES,
                                          GradDivPenalty)):
            raise TypeError('the stabilizations must be ghost or grad-div '
                            'penalties')

        # A mixed ghost penalty acts on the velocity and the pressure at once
        if isinstance(stabilization, MixedGhostPenalty):
            if not isinstance(element, (StokesElement,
                                        NavierStokesElement)):
                raise ValueError('a mixed ghost penalty needs a Stokes or a '
                                 'Navier-Stokes element')
        elif not isinstance(stabilization.trace, traces):
            raise ValueError('the trace of a stabilization must be one of '
                             'the element')

        if stabilization.patch is not patch:
            raise ValueError('the cells of a stabilization must lie on the '
                             'patch of the space')


def _galerkin(
    element: PoissonElement | StokesElement | ElasticityElement,
) -> bool:
    """Whether an element is the Galerkin Stokes or Navier-Stokes one, the
    only ones that assemble a velocity mapped by Piola."""
    if isinstance(element, NavierStokesElement):
        return (not element.pressure_stabilization
                and not element.streamline_upwind)

    return isinstance(element, StokesElement) and element.stabilization is None


def _held(
    element: PoissonElement | StokesElement | ElasticityElement,
    space: FunctionSpace | MixedFunctionSpace,
    pressure_reference: npt.ArrayLike | None,
    walls: bool,
    fixed: tuple[npt.ArrayLike, npt.ArrayLike] | None,
    num_entries: int,
) -> tuple[npt.NDArray[np.integer], npt.NDArray[np.float64]]:
    """Entries of the system held at values: the fixed ones at theirs, then
    those of the walls of a fluid and the pressure pinned near a reference
    point, that of the function whose control point lies nearest, at zero,
    checked to lie in the system, each once."""
    entries = np.zeros(0, dtype=PETSc.IntType)
    values = np.zeros(0)

    if fixed is not None:
        try:
            entries, values = fixed
        except (TypeError, ValueError):
            raise ValueError('the fixed entries must be a pair of indices '
                             'and values') from None

        entries = np.asarray(entries, dtype=PETSc.IntType).ravel()

        # A copy of the values, which fixed_values changes in place
        values = np.array(values, dtype=np.float64).ravel()

        if values.shape != entries.shape:
            raise ValueError('the fixed entries must have one value each')

        if entries.size and (entries.min() < 0
                             or entries.max() >= num_entries):
            raise ValueError('the fixed entries must lie in the system')

    if walls:
        held = _walls(element, space)
        entries = np.append(entries, held).astype(PETSc.IntType)
        values = np.append(values, np.zeros(len(held)))

    if pressure_reference is not None:
        pinned = _pinned(element, space, pressure_reference)
        entries = np.append(entries, pinned).astype(PETSc.IntType)
        values = np.append(values, 0.)

    if len(np.unique(entries)) != len(entries):
        raise ValueError('an entry can be held only once')

    return entries, values


def _walls(
    element: PoissonElement | StokesElement | ElasticityElement,
    space: FunctionSpace | MixedFunctionSpace,
) -> npt.NDArray[np.integer]:
    """Rows of the system that the walls of a fluid on a space of a field
    per component hold at zero: those of every velocity function that does
    not vanish on the boundary of the patch, and on a divergence-conforming
    space those of the pressure functions at its corners, where every
    divergence of the held velocity vanishes and they alone do not."""
    pressure = element._pressure_component

    # A field of one component for each component of the velocity and for
    # the pressure
    if (pressure is None or not isinstance(space, MixedFunctionSpace)
            or len(space.fields) != 3
            or any(field.block_size != 1 for field in space.fields)):
        raise ValueError('walls need a fluid on a space of a field per '
                         'component')

    entries = [space.offsets[component]
               + space.fields[component].boundary_dofs
               for component in range(3) if component != pressure]

    # The functions first or last along both directions
    if _divergence_conforming(space, pressure):
        field = space.fields[pressure]
        corners = np.intersect1d(field.side_dofs(0), field.side_dofs(1))
        entries.append(space.offsets[pressure] + corners)

    return np.concatenate(entries).astype(PETSc.IntType)


def _divergence_conforming(
    space: MixedFunctionSpace,
    pressure: int,
) -> bool:
    """Whether the fields of a fluid make a divergence-conforming space,
    whose derivative along each direction a maps the component a of the
    velocity onto the pressure space: that component is one degree above
    the pressure along a, on its knots with each end once more, and of its
    degree and knots along the other direction."""
    field = space.fields[pressure]
    velocities = [space.fields[component] for component in range(3)
                  if component != pressure]

    for component, velocity in enumerate(velocities):
        for direction in range(2):
            raised = int(direction == component)
            knots = velocity.knots[direction]

            if raised:
                knots = knots[1:-1]

            if (velocity.degrees[direction]
                    != field.degrees[direction] + raised
                    or not np.array_equal(knots, field.knots[direction])):
                return False

    return True


def _pinned(
    element: PoissonElement | StokesElement | ElasticityElement,
    space: FunctionSpace | MixedFunctionSpace,
    pressure_reference: npt.ArrayLike,
) -> int:
    """Row of the system of the pressure pinned near a reference point, that
    of the function whose control point lies nearest, or the image of its
    Greville point on a patch mapped in closed form."""
    if element._pressure_component is None:
        raise ValueError('a pressure reference needs an element with a '
                         'pressure')

    point = np.asarray(pressure_reference, dtype=np.float64)

    if point.shape != (2,):
        raise ValueError('the pressure reference must be a point of the '
                         'plane')

    # The pressure is a component of the one field, or a field of its own
    component = element._pressure_component
    field, offset = space, 0

    if isinstance(space, MixedFunctionSpace):
        field, offset = space.fields[component], space.offsets[component]
        component = 0

    # The control points of the functions, or the images of their Greville
    # points through a map in closed form, which has none
    if field.patch.closed_form:
        anchors = field.patch.map_points(field._greville_points())
    else:
        anchors = field.control_points

    distances = np.linalg.norm(anchors - point, axis=1)
    nearest = int(np.argmin(distances))

    return offset + field.block_size * nearest + component


def _cell_weights(
    quadrature: QuadratureDomain,
    cell_weights: npt.ArrayLike | None,
    on_faces: bool,
) -> npt.NDArray[np.float64]:
    """Weights of the test functions on the cells of a quadrature, one
    without them, checked to be one per cell. They are contiguous, as the
    form of the problem reads them where they lie."""
    # Without weights, every condition across faces would see no jump
    if cell_weights is None and on_faces:
        raise ValueError('conditions across faces need cell weights')

    # The quadrature lies on the elements of the patch, its cells
    num_cells = quadrature.grid.num_elements

    if cell_weights is None:
        return np.ones(num_cells)

    cell_weights = np.ascontiguousarray(cell_weights, dtype=np.float64)

    if cell_weights.shape != (num_cells,):
        raise ValueError('the cell weights must give one value per cell')

    return cell_weights


def _free_discarded() -> None:
    """Free the PETSc objects of the problems discarded so far, which PETSc
    keeps in a queue after Python collects them until asked to destroy them.
    Those of the problems here lie on the communicator of one process."""
    PETSc.garbage_cleanup(PETSc.COMM_SELF)


def _linear_solver(
    operator: PETSc.Mat,
    prefix: str,
    options: dict[str, object] | None,
) -> PETSc.KSP:
    """PETSc linear solver of an operator, set up from options under a
    prefix."""
    solver = PETSc.KSP().create(PETSc.COMM_SELF)
    solver.setOperators(operator)
    _set_from_options(solver, prefix,
                      _direct_options() if options is None else options)

    return solver


def _nonlinear_solver(
    problem: NonlinearProblem,
    prefix: str,
    options: dict[str, object] | None,
) -> PETSc.SNES:
    """PETSc nonlinear solver of a problem, set up from options under a
    prefix, which reach its linear solver too. Without them, the Newton's
    method of PETSc, with its line search, factorizes each tangent."""
    solver = PETSc.SNES().create(PETSc.COMM_SELF)

    # What the assembly reads rather than the problem, which holds the solver:
    # a discarded problem then leaves at once, not when Python seeks cycles.
    # No PETSc object of Python's among them, which, released as PETSc
    # destroys the solver, would never be freed: the assembler keeps the
    # tangent of the stabilizations itself
    assembly = (problem._form, problem._assembler, problem._held)
    solver.setFunction(_evaluate_residual, problem._b, args=assembly)
    solver.setJacobian(_evaluate_tangent, problem._tangent, args=assembly)

    # After the function and the tangent, which the options may act on
    _set_from_options(solver, prefix,
                      _direct_options() if options is None else options)

    return solver


def _evaluate_residual(
    solver: PETSc.SNES,
    x: PETSc.Vec,
    residual: PETSc.Vec,
    form: _cpp.Form2d | _cpp.THBForm2d,
    assembler: _cpp.Assembler2d,
    held: tuple[npt.NDArray[np.integer], npt.NDArray[np.float64]],
) -> None:
    """Assemble the residual at coefficients into the vector the solver
    gives, which its line search may change for one of its own."""
    assembler.start_residual(x)
    form.assemble_residual(assembler, x)
    assembler.residual.copy(residual)

    # The equations of the held entries keep them at their values
    entries, values = held

    if entries.size:
        residual.setValues(entries, x.getValues(entries) - values)
        residual.assemble()


def _evaluate_tangent(
    solver: PETSc.SNES,
    x: PETSc.Vec,
    tangent: PETSc.Mat,
    preconditioner: PETSc.Mat,
    form: _cpp.Form2d | _cpp.THBForm2d,
    assembler: _cpp.Assembler2d,
    held: tuple[npt.NDArray[np.integer], npt.NDArray[np.float64]],
) -> None:
    """Assemble the tangent at coefficients, the matrix the solver was
    given."""
    assembler.start_tangent()
    form.assemble_tangent(assembler, x)
    assembled = assembler.tangent

    # Rows and columns rather than rows, whose structure PETSc would drop for
    # the next assembly
    entries, _ = held

    if entries.size:
        assembled.zeroRowsColumns(entries, diag=1.)


def _direct_options() -> dict[str, object]:
    """Options of a linear solver that factorizes its operator."""
    options = {'ksp_type': 'preonly', 'pc_type': 'lu'}

    # MUMPS also factorizes the indefinite systems of mixed problems
    if PETSc.Sys.hasExternalPackage('mumps'):
        options['pc_factor_mat_solver_type'] = 'mumps'

    return options


def _set_from_options(
    solver: PETSc.KSP | PETSc.SNES,
    prefix: str,
    options: dict[str, object],
) -> None:
    """Set up a PETSc solver from options under a prefix, which leave the
    options database once applied."""
    solver.setOptionsPrefix(prefix)

    # By their full names, as PETSc prefixes the values it sets but not
    # those it clears
    database = PETSc.Options()

    for key, value in options.items():
        database[prefix + key] = value

    solver.setFromOptions()

    for key in options:
        del database[prefix + key]
