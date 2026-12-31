# Copyright (c) 2026 Mario Caballero
# SPDX-License-Identifier: MIT

"""Conditions, what a problem prescribes on a boundary

A condition prescribes data along a boundary through a trace of an element:
a penalty imposes values on the trace, Nitsche's method imposes them
consistently through the flux conjugate to the trace, Lagrange multipliers
impose them exactly as unknowns of their own, and a Neumann condition loads
the trace of the test functions with natural data, such as a flux.
Nitsche's method on faces imposes them across the faces of the cells where
their weights jump, as the generalized shifted boundary method does, and
multipliers on faces impose there the normal velocity of a fluid.
A trace of several components, such as the velocity of `StokesElement`,
takes as many values per point, each acting on its component. A condition
holds its data and where it applies, and a problem assembles it with the
element. Its values can change between solves, as in a time loop.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from iguana import cpp as _cpp
from iguana.boundary import Boundary
from iguana.element import (ElasticityElement, NavierStokesElement,
                            PoissonElement, StokesElement)
from iguana.embedding import CellType, SurrogateBoundary
from iguana.patch import PlanarPatch, _uniform_knots
from iguana.quadrature import QuadratureBoundary

# The traces conditions act on, of one value per point or of several
_TRACES = (PoissonElement.U, StokesElement.U, ElasticityElement.U)


class PenaltyCondition:
    """Values imposed on a trace of an element along a boundary through a
    penalty."""

    def __init__(
        self,
        trace: PoissonElement.U | StokesElement.U | ElasticityElement.U,
        quadrature: QuadratureBoundary,
        values: (npt.ArrayLike
                 | Callable[[npt.NDArray[np.float64]], npt.ArrayLike]),
        penalty: float,
    ) -> None:
        """Initialize the condition imposing values on a trace.

        The penalty weighs the imposed values against the rest of the
        problem. The error decays like one over the penalty, which a larger
        one buys with a worse conditioning.

        On a shifted quadrature, the values are imposed on the Taylor
        expansion of the trace from each point to its closest point, the
        shifted penalty. Alone it is not consistent: nothing balances the
        flux of the field across the surrogate boundary, so the error stays
        of the order of the cells, whatever the penalty. `NitscheCondition`
        imposes the values consistently.

        Args:
            trace: The trace whose values are imposed, such as the field u
                of `PoissonElement`, the velocity u of `StokesElement` or
                the displacement u of `ElasticityElement`.
            quadrature: The quadrature of the boundary the values are
                imposed along.
            values: The values imposed at each point of the quadrature, in
                its order, one per point or two for a vector, or a
                function that takes the points where they apply,
                `quadrature.projections` of shape `(num_points, 2)`, and
                returns those values.
            penalty: The penalty, positive.

        Raises:
            TypeError: If the trace is not the trace of an element, or if
                the quadrature is not a boundary quadrature.
            ValueError: If the values are not those of the trace at each
                point, or if the penalty is not positive.
        """
        if not isinstance(trace, _TRACES):
            raise TypeError('the trace must be the trace of an element')

        if not isinstance(quadrature, QuadratureBoundary):
            raise TypeError('the quadrature must be a boundary quadrature')

        values = _values(quadrature.projections, values, trace._shape)

        if not penalty > 0.:
            raise ValueError('the penalty must be positive')

        self._trace = trace
        self._quadrature = quadrature
        self._values = values
        self._penalty = float(penalty)

    @property
    def trace(
        self,
    ) -> PoissonElement.U | StokesElement.U | ElasticityElement.U:
        """The trace whose values are imposed."""
        return self._trace

    @property
    def quadrature(self) -> QuadratureBoundary:
        """The quadrature of the boundary the values are imposed along."""
        return self._quadrature

    @property
    def values(self) -> npt.NDArray[np.float64]:
        """Values imposed at each point of the quadrature, of shape
        `(num_points,)`, or `(num_points, 2)` for a vector. They are set
        as at initialization, by their values or by a function of the points
        where they apply."""
        return _given(self._values, self._trace._shape)

    @values.setter
    def values(
        self,
        values: (npt.ArrayLike
                 | Callable[[npt.NDArray[np.float64]], npt.ArrayLike]),
    ) -> None:
        self._values[...] = _values(self._quadrature.projections, values,
                                    self._trace._shape)

    @property
    def penalty(self) -> float:
        """The penalty."""
        return self._penalty

    def _add_to(self, form: _cpp.Form2d | _cpp.THBForm2d) -> None:
        """Add the integral of the condition to the compiled form of a
        planar problem, which reads its values where they lie."""
        traces = self._trace._cpp_traces(self._quadrature.patch)

        for trace, values in zip(traces, self._values):
            condition = self._quadrature.patch._cpp_class(
                'PenaltyCondition2d')(trace, self._penalty)
            _add_along(form, condition, self._quadrature, values)

    def __repr__(self) -> str:
        return f'PenaltyCondition({self._trace!r}, penalty={self._penalty})'


class NitscheCondition:
    """Values imposed on a trace of an element along a boundary by
    Nitsche's method."""

    def __init__(
        self,
        trace: PoissonElement.U | StokesElement.U | ElasticityElement.U,
        quadrature: QuadratureBoundary,
        values: (npt.ArrayLike
                 | Callable[[npt.NDArray[np.float64]], npt.ArrayLike]),
        penalty: float,
        symmetric: bool = True,
        test_pressure: bool = True,
    ) -> None:
        """Initialize the condition imposing values on a trace.

        Nitsche's method keeps the boundary term of the weak form, which
        pairs the trace with its flux, such as the normal derivative of the
        field u of the Poisson element, and adds its adjoint and a penalty
        scaled by the size of the elements. Unlike a penalty alone, it is
        consistent: the error decays with the order of the space for any
        penalty large enough to keep the method stable, about ten times the
        square of the degree of the patch, times the viscosity for the
        velocity of a fluid and about λ + 2 μ for the displacement of a
        solid, whose fluxes are the tractions. That of a solid holds under
        small displacements, so that only a `LinearProblem` takes the
        condition on it.

        The adjoint may instead take the opposite sign, the skew-symmetric
        method, which is stable without a penalty and so takes any
        non-negative one, zero included. Its system is not symmetric, and,
        not being adjoint consistent, it may lose up to half an order of the
        L2 rate at low degree. On the velocity of a fluid, whose saddle point
        is symmetric, only the viscous traction of the adjoint changes sign:
        the method tests with σ(v, −q) n, so that the pressure q pairs with
        the normal velocity as in the symmetric method, as the boundary term
        pairs the velocity with p.

        On a shifted quadrature, the adjoint and the penalty act on the
        Taylor expansion of the trace from each point to its closest point,
        while the boundary term stays at the points, as the shifted boundary
        method needs.

        The velocity of a fluid may leave the pressure out of its test side,
        so that only the continuity equation tests the pressure functions,
        which keeps a velocity on a divergence-conforming space free of
        divergence. The pressure stays in the momentum equation, through the
        boundary term.

        Args:
            trace: The trace whose values are imposed, such as the field u
                of `PoissonElement`, the velocity u of `StokesElement` or
                the displacement u of `ElasticityElement`.
            quadrature: The quadrature of the boundary the values are
                imposed along.
            values: The values imposed at each point of the quadrature, in
                its order, one per point or two for a vector, or a
                function that takes the points where they apply,
                `quadrature.projections` of shape `(num_points, 2)`, and
                returns those values.
            penalty: The penalty, which the size of the elements scales,
                positive for the symmetric method and non-negative for the
                skew-symmetric one.
            symmetric: Whether the method is symmetric, rather than
                skew-symmetric.
            test_pressure: Whether the pressure functions take part in the
                test side, as they do unless a velocity leaves them out,
                with the sign of the symmetric method in either method.

        Raises:
            TypeError: If the trace is not the trace of an element, or if
                the quadrature is not a boundary quadrature.
            ValueError: If the values are not those of the trace at each
                point, if the penalty is negative, or zero for the symmetric
                method, or if a trace other than the velocity of a fluid
                leaves out the pressure.
        """
        if not isinstance(trace, _TRACES):
            raise TypeError('the trace must be the trace of an element')

        if not isinstance(quadrature, QuadratureBoundary):
            raise TypeError('the quadrature must be a boundary quadrature')

        values = _values(quadrature.projections, values, trace._shape)

        # Only the symmetric method needs a penalty to be stable
        if symmetric and not penalty > 0.:
            raise ValueError('the penalty must be positive')

        if not penalty >= 0.:
            raise ValueError('the penalty must be non-negative')

        _check_test_pressure(trace, test_pressure)

        self._trace = trace
        self._quadrature = quadrature
        self._values = values
        self._penalty = float(penalty)
        self._symmetric = bool(symmetric)
        self._test_pressure = bool(test_pressure)

    @property
    def trace(
        self,
    ) -> PoissonElement.U | StokesElement.U | ElasticityElement.U:
        """The trace whose values are imposed."""
        return self._trace

    @property
    def quadrature(self) -> QuadratureBoundary:
        """The quadrature of the boundary the values are imposed along."""
        return self._quadrature

    @property
    def values(self) -> npt.NDArray[np.float64]:
        """Values imposed at each point of the quadrature, of shape
        `(num_points,)`, or `(num_points, 2)` for a vector. They are set
        as at initialization, by their values or by a function of the points
        where they apply."""
        return _given(self._values, self._trace._shape)

    @values.setter
    def values(
        self,
        values: (npt.ArrayLike
                 | Callable[[npt.NDArray[np.float64]], npt.ArrayLike]),
    ) -> None:
        self._values[...] = _values(self._quadrature.projections, values,
                                    self._trace._shape)

    @property
    def penalty(self) -> float:
        """The penalty."""
        return self._penalty

    @property
    def symmetric(self) -> bool:
        """Whether the method is symmetric, rather than skew-symmetric."""
        return self._symmetric

    @property
    def test_pressure(self) -> bool:
        """Whether the pressure functions take part in the test side."""
        return self._test_pressure

    def _add_to(self, form: _cpp.Form2d | _cpp.THBForm2d) -> None:
        """Add the integral of the condition to the compiled form of a
        planar problem, which reads its values where they lie."""
        patch = self._quadrature.patch
        test_traces, test_fluxes = _test_side(self._trace, patch,
                                              self._test_pressure,
                                              self._symmetric)

        for trace, flux, test_trace, test_flux, values in zip(
                self._trace._cpp_traces(patch), self._trace._cpp_fluxes(patch),
                test_traces, test_fluxes, self._values):
            condition = patch._cpp_class('NitscheCondition2d')(
                trace, flux, test_trace, test_flux, self._penalty,
                self._symmetric)
            _add_along(form, condition, self._quadrature, values)

    def __repr__(self) -> str:
        skew = '' if self._symmetric else ', symmetric=False'
        pressure = '' if self._test_pressure else ', test_pressure=False'
        return (f'NitscheCondition({self._trace!r}, '
                f'penalty={self._penalty}{skew}{pressure})')


class NeumannCondition:
    """Natural data, such as a flux, loading a trace of an element along a
    boundary."""

    def __init__(
        self,
        trace: PoissonElement.U | StokesElement.U | ElasticityElement.U,
        quadrature: QuadratureBoundary,
        values: (npt.ArrayLike
                 | Callable[[npt.NDArray[np.float64]], npt.ArrayLike]),
    ) -> None:
        """Initialize the condition loading a trace with natural data.

        The data is the boundary term of the weak form where it is known,
        so it adds a load and no stiffness. For the field u of the Poisson
        element it is the outward flux ∂u/∂n, and for the velocity of the
        Stokes element or the displacement of a solid the traction. Data
        that depends on the normal is given at the points, from the
        normals of the quadrature, such as
        `quadrature.normals @ gradient`.

        Args:
            trace: The trace of the test functions the data does work on,
                such as the field u of `PoissonElement` for a flux, or
                the velocity u of `StokesElement` or the displacement u
                of `ElasticityElement` for a traction.
            quadrature: The quadrature of the boundary the data is given
                along, not shifted.
            values: The data at each point of the quadrature, in its order,
                one value per point or two for a vector, or a function
                that takes their positions, of shape `(num_points, 2)`, and
                returns it.

        Raises:
            TypeError: If the trace is not the trace of an element, or if
                the quadrature is not a boundary quadrature.
            ValueError: If the quadrature is shifted, whose flux would need
                the gradients at the closest points, or if the values are
                not those of the trace at each point.
        """
        if not isinstance(trace, _TRACES):
            raise TypeError('the trace must be the trace of an element')

        if not isinstance(quadrature, QuadratureBoundary):
            raise TypeError('the quadrature must be a boundary quadrature')

        if quadrature.order is not None:
            raise ValueError('the quadrature must not be shifted')

        self._trace = trace
        self._quadrature = quadrature
        self._values = _values(quadrature.positions, values, trace._shape)

    @property
    def trace(
        self,
    ) -> PoissonElement.U | StokesElement.U | ElasticityElement.U:
        """The trace of the test functions the data does work on."""
        return self._trace

    @property
    def quadrature(self) -> QuadratureBoundary:
        """The quadrature of the boundary the data is given along."""
        return self._quadrature

    @property
    def values(self) -> npt.NDArray[np.float64]:
        """Data at each point of the quadrature, of shape `(num_points,)`,
        or `(num_points, 2)` for a vector. It is set as at
        initialization, by its values or by a function of the positions of
        the points."""
        return _given(self._values, self._trace._shape)

    @values.setter
    def values(
        self,
        values: (npt.ArrayLike
                 | Callable[[npt.NDArray[np.float64]], npt.ArrayLike]),
    ) -> None:
        self._values[...] = _values(self._quadrature.positions, values,
                                    self._trace._shape)

    def _add_to(self, form: _cpp.Form2d | _cpp.THBForm2d) -> None:
        """Add the integral of the condition, a load, to the compiled form of
        a planar problem, which reads its values where they lie."""
        traces = self._trace._cpp_traces(self._quadrature.patch)

        for trace, values in zip(traces, self._values):
            condition = self._quadrature.patch._cpp_class(
                'NeumannCondition2d')(trace)
            form.add_boundary_integral(condition,
                                       self._quadrature._cpp_object, values)

    def __repr__(self) -> str:
        return f'NeumannCondition({self._trace!r})'


class LagrangeMultiplierCondition:
    """Values imposed exactly on a trace of an element along a boundary
    through Lagrange multipliers."""

    def __init__(
        self,
        trace: PoissonElement.U | StokesElement.U | ElasticityElement.U,
        quadrature: QuadratureBoundary,
        values: (npt.ArrayLike
                 | Callable[[npt.NDArray[np.float64]], npt.ArrayLike]),
        *,
        normal: bool = False,
        degree: int | None = None,
        elements: int | Sequence[int] | None = None,
    ) -> None:
        """Initialize the condition imposing values on a trace.

        The multipliers are unknowns of their own, which the problem solves
        for with the field, as a saddle point. They are B-splines on each
        face of the boundary, in the parameter of the face, with no
        continuity across its ends. They must be coarser than the cells of
        the patch for the problem to be stable. Solved, they are the flux
        conjugate to the trace with its sign changed: −∂u/∂n for the field
        u of `PoissonElement`, and minus the traction for the velocity of
        `StokesElement` or the displacement of `ElasticityElement`. On a
        boundary inside the domain of the field, they are the jump of the
        flux across it.

        The volume terms must leave their boundary terms on the boundary
        itself, as on a boundary the patch fits, or with cut cells
        integrated over their part inside it. Weighted by the volume
        fractions of the generalized shifted boundary method, they leave
        them on the faces where the weights jump instead, which only
        `SkeletonMultiplierCondition` balances.

        With `normal`, one multiplier per point imposes the normal
        component u · n of a vector trace alone, leaving its tangential
        component free, as on a slip wall.

        Args:
            trace: The trace whose values are imposed, such as the field u
                of `PoissonElement`, the velocity u of `StokesElement` or
                the displacement u of `ElasticityElement`.
            quadrature: The quadrature of the boundary the values are
                imposed along, a boundary of curves, whose faces the
                multipliers follow as it moves.
            values: The values imposed at each point of the quadrature, in
                its order, one per point or two for a vector, or a
                function that takes their positions, of shape
                `(num_points, 2)`, and returns them. With `normal`, their
                normal component is imposed.
            normal: Whether to impose the normal component of a vector
                trace alone.
            degree: Degree of the multipliers, nonnegative. Without it, one
                less than the highest degree of the patch.
            elements: Number of elements of the multipliers on each face,
                positive, one for every face or one per face. Without it,
                one per two cells of the patch the face crosses, and at
                least one.

        Raises:
            TypeError: If the trace is not the trace of an element, or if
                the quadrature is not a boundary quadrature.
            ValueError: If the quadrature lies along a surrogate boundary,
                whose faces are sides of cells, if `normal` is asked of a
                trace of one value per point, if the values are not those
                of the trace at each point, if the degree is negative, or
                if the elements are not positive or not one per face.
        """
        if not isinstance(trace, _TRACES):
            raise TypeError('the trace must be the trace of an element')

        if not isinstance(quadrature, QuadratureBoundary):
            raise TypeError('the quadrature must be a boundary quadrature')

        # A shifted quadrature lies along a surrogate boundary too
        if isinstance(quadrature.boundary, SurrogateBoundary):
            raise ValueError('the quadrature must lie along a boundary of '
                             'curves')

        if normal and trace._shape == ():
            raise ValueError('only a vector trace has a normal component')

        self._trace = trace
        self._quadrature = quadrature
        self._normal = bool(normal)
        self._values = _values(quadrature.positions, values, trace._shape)

        # The normal component, which the form reads where it lies
        self._normal_values = (self._normal_component() if self._normal
                               else None)

        if degree is None:
            degree = max(max(quadrature.patch.degrees) - 1, 0)

        self._degree = int(degree)
        self._elements, bases = _multiplier_bases(quadrature, self._degree,
                                                  elements)

        # One condition for the normal, or one per component
        traces = trace._cpp_traces(quadrature.patch)
        condition = quadrature.patch._cpp_class(
            'LagrangeMultiplierCondition2d')

        if self._normal:
            self._cpp_conditions = [
                condition(traces, bases, quadrature._cpp_object)]
        else:
            self._cpp_conditions = [
                condition(component, bases, quadrature._cpp_object)
                for component in traces]

        # Coefficients of the multipliers of each compiled condition, which
        # a solve sets
        self._coefficients: list[npt.NDArray[np.float64]] | None = None

    @property
    def trace(
        self,
    ) -> PoissonElement.U | StokesElement.U | ElasticityElement.U:
        """The trace whose values are imposed."""
        return self._trace

    @property
    def quadrature(self) -> QuadratureBoundary:
        """The quadrature of the boundary the values are imposed along."""
        return self._quadrature

    @property
    def values(self) -> npt.NDArray[np.float64]:
        """Values imposed at each point of the quadrature, of shape
        `(num_points,)`, or `(num_points, 2)` for a vector, of which only
        the normal component is imposed with `normal`. They are set as at
        initialization, by their values or by a function of the positions
        of the points."""
        return _given(self._values, self._trace._shape)

    @values.setter
    def values(
        self,
        values: (npt.ArrayLike
                 | Callable[[npt.NDArray[np.float64]], npt.ArrayLike]),
    ) -> None:
        self._values[...] = _values(self._quadrature.positions, values,
                                    self._trace._shape)

        if self._normal:
            self._normal_values[...] = self._normal_component()

    @property
    def normal(self) -> bool:
        """Whether the normal component of a vector trace alone is
        imposed."""
        return self._normal

    @property
    def degree(self) -> int:
        """Degree of the multipliers."""
        return self._degree

    @property
    def elements(self) -> tuple[int, ...]:
        """Number of elements of the multipliers on each face."""
        return self._elements

    @property
    def multipliers(self) -> npt.NDArray[np.float64] | None:
        """Values of the multipliers at each point of the quadrature once a
        problem has solved for them, or `None` before: of shape
        `(num_points,)`, or `(num_points, 2)` for a vector without
        `normal`."""
        if self._coefficients is None:
            return None

        values = [condition.values(coefficients)
                  for condition, coefficients in zip(self._cpp_conditions,
                                                     self._coefficients)]

        if len(values) == 1:
            return values[0]

        return np.column_stack(values)

    def _normal_component(self) -> npt.NDArray[np.float64]:
        """Normal component of the values at each point, along the normals
        of the quadrature."""
        return np.einsum('ij,ji->i', self._quadrature.normals, self._values)

    def _add_to(self, form: _cpp.Form2d | _cpp.THBForm2d) -> None:
        """Add the integrals of the compiled conditions to the compiled form
        of a planar problem, which reads their values where they lie. Its
        assembler must number their multipliers."""
        if self._normal:
            form.add_multiplier_integral(self._cpp_conditions[0],
                                         self._normal_values)
            return

        for condition, values in zip(self._cpp_conditions, self._values):
            form.add_multiplier_integral(condition, values)

    def __repr__(self) -> str:
        normal = ', normal=True' if self._normal else ''

        return (f'LagrangeMultiplierCondition({self._trace!r}, '
                f'degree={self._degree}{normal})')


class Derivatives:
    """The source of a condition shifted with an equation, given by its
    Cartesian derivatives, such as the exact ones of a formula."""

    def __init__(
        self,
        function: Callable[[npt.NDArray[np.float64], int], npt.ArrayLike],
    ) -> None:
        """Initialize the source from a function giving its derivatives.

        Args:
            function: A function that takes points of shape
                `(num_points, 2)` and a total order, and returns the
                derivatives d_x^a d_y^b of the source with a + b up to that
                order at each point, of shape `(num_points, num_terms)`, or
                `(num_points, num_terms, 2)` for the body force of
                `StokesElement`. The terms run over b and, for each, over a,
                with a running fastest: (0, 0), (1, 0), ..., (order, 0),
                (0, 1), ..., (0, order).

        Raises:
            TypeError: If the function is not callable.
        """
        if not callable(function):
            raise TypeError('the derivatives must be a function of the points '
                            'and an order')

        self._function = function

    def _at(
        self,
        points: npt.NDArray[np.float64],
        order: int,
        shape: tuple[int, ...] = (),
    ) -> npt.NDArray[np.float64]:
        """The derivatives at points up to an order, checked to give each
        point one per term, of the shape of the source, and none below order
        zero."""
        num_terms = (order + 1) * (order + 2) // 2 if order >= 0 else 0

        if num_terms == 0:
            return np.zeros((len(points), 0, *shape))

        derivatives = np.asarray(self._function(points, order),
                                 dtype=np.float64)

        if derivatives.shape != (len(points), num_terms, *shape):
            raise ValueError('the derivatives must give each point one value '
                             'per term of the order')

        return derivatives

    def __repr__(self) -> str:
        return f'Derivatives({self._function!r})'


class SkeletonNitscheCondition:
    """Values imposed on a trace of an element by Nitsche's method across the
    faces of a patch where the weights of the cells jump, as the
    generalized shifted boundary method does."""

    def __init__(
        self,
        trace: PoissonElement.U | StokesElement.U | ElasticityElement.U,
        patch: PlanarPatch,
        cell_types: Sequence[CellType],
        boundary: Boundary,
        values: (npt.ArrayLike
                 | Callable[[npt.NDArray[np.float64]], npt.ArrayLike]),
        penalty: float,
        order: int | None = None,
        source: (Callable[[npt.NDArray[np.float64]], npt.ArrayLike]
                 | Derivatives | None) = None,
        center: str = 'boundary',
        symmetric: bool = True,
        num_points: int | None = None,
        test_pressure: bool = True,
    ) -> None:
        """Initialize the condition imposing values on a trace.

        The condition acts on the faces between cells whose weights, the
        volume fractions a problem takes as `cell_weights`, may differ:
        those between cells of different types or between two cut cells.
        On each, the jump of the weights scales Nitsche's terms, over the
        means of the two cells weighted by them, and each cell expands its
        own functions to the closest point on the boundary of every face
        point, where the values apply. With weights of one inside and zero
        elsewhere, it is Nitsche's condition on the surrogate boundary. As
        for `NitscheCondition`, the method may instead be skew-symmetric,
        stable without a penalty, testing the velocity of a fluid with
        σ(v, −q) n.

        The expansion is a Taylor series of the functions of each cell.
        With the source of the Poisson equation it is instead the series of
        the solution from the closest point along the line to the face
        point, whose derivatives along that line from the second on the
        equation gives, through the terms of its residual. So does the
        velocity of `StokesElement` with the body force of the Stokes
        equation, whose momentum equation also takes the pressure gradient.
        It keeps the condition coercive at high degree, and needs neither
        the normal nor the curvature of the boundary, which may have
        corners. The series may instead expand from the face point: the
        Taylor series of the functions of each cell less the terms of the
        residual there, which take the source at the face point. The source
        must then extend smoothly beyond the domain, to the face points
        outside it. A velocity mapped by Piola takes the Taylor series alone
        so far, mapped at the closest point.

        The series takes the derivatives of the source, given in one of two
        ways:

        - as `Derivatives`, its Cartesian derivatives at the closest points,
          or at the face points from the surrogate, such as the exact ones
          of a formula;
        - as a function of points whose values are interpolated in the basis
          of the patch, so that its derivatives are those of the
          interpolant. This suits a source known only at points, such as
          that of a coupled solver.

        Only faces between two cells carry it, so the cells of non-zero
        weight must stay off the edge of the patch.

        The velocity of a fluid may leave the pressure out of its test side,
        as for `NitscheCondition`: from the traction of its adjoint, and from
        the pressure gradient of a shift rewritten with the equation.

        As for `NitscheCondition`, only a `LinearProblem` takes the condition
        on the displacement of a solid.

        Args:
            trace: The trace whose values are imposed, such as the field u
                of `PoissonElement`, the velocity u of `StokesElement` or
                the displacement u of `ElasticityElement`.
            patch: The background patch, a planar patch with an affine map
                or that of a disk, whose elements are the cells.
            cell_types: The type of each element of the patch, with the
                first direction running fastest.
            boundary: The true boundary, made of curves in the plane of the
                patch, where the values apply.
            values: The values imposed at the closest point of each face
                point, one per point or two for a vector, or a function
                that takes those closest points, of shape `(num_points, 2)`,
                and returns their values.
            penalty: The penalty, which the size of the cells scales,
                positive for the symmetric method and non-negative for the
                skew-symmetric one, as for `NitscheCondition`.
            order: Total order of the Taylor expansion towards the
                boundary, or of the series rewritten with the equation with
                a source, nonnegative. Without it, the highest degree of the
                patch. The sum of the degrees of the patch reproduces the
                polynomial of each cell at the closest point.
            source: The source f of the Poisson equation −Δu = f, or for
                the velocity the body force f of the Stokes equation
                −μ Δu + ∇p = f, as its `Derivatives` or as a function of
                points of the patch returning its values, one per point or
                two for the body force, to interpolate, with which the
                expansion is the series rewritten with the equation. Without
                it, the Taylor series.
            center: Where the series rewritten with the equation expands
                from: `'boundary'`, the closest points, or `'surrogate'`,
                the face points.
            symmetric: Whether the method is symmetric, rather than
                skew-symmetric.
            num_points: The Gauss points on each face, positive. Without
                them, one more than the highest degree of the patch.
            test_pressure: Whether the pressure functions take part in the
                test side, as they do unless a velocity leaves them out,
                with the sign of the symmetric method in either method, as
                for `NitscheCondition`.

        Raises:
            TypeError: If the trace is not the trace of an element, if the
                patch is not a planar patch, if the boundary is not a
                boundary, if a source is neither `Derivatives` nor a
                function of the points, or if a source is given on a
                refined patch, whose shift with the equation is not
                available so far.
            ValueError: If there is not one cell type per element, if the
                map of the patch is neither affine nor that of a disk, if the
                values are not those of the trace at each point, if the
                penalty is negative, or zero for the symmetric method, if the
                order is negative, if the center is neither the boundary nor
                the surrogate, if the number of points is not positive, if a
                trace other than the velocity of a fluid leaves out the
                pressure, or, with a source, if the trace is that of a solid
                or of a Navier-Stokes element, if it does not give each point
                the values of the source, its derivatives one per term of
                their order, or if an interpolated source needs derivatives
                above the degree of the patch.
        """
        if not isinstance(trace, _TRACES):
            raise TypeError('the trace must be the trace of an element')

        quadrature, projection = _jump_faces(patch, cell_types, boundary,
                                             num_points)

        # Only the symmetric method needs a penalty to be stable
        if symmetric and not penalty > 0.:
            raise ValueError('the penalty must be positive')

        if not penalty >= 0.:
            raise ValueError('the penalty must be non-negative')

        _check_test_pressure(trace, test_pressure)

        if order is None:
            order = max(patch.degrees)

        if order < 0:
            raise ValueError('the order must be non-negative')

        if center not in ('boundary', 'surrogate'):
            raise ValueError('the center must be the boundary or the '
                             'surrogate')

        if source is not None:
            # The equation rewrites the shift of these traces alone
            if not isinstance(trace, (PoissonElement.U, StokesElement.U)):
                raise ValueError('a solid has no shift with the equation')

            # The shift holds the Stokes equation, without the convection
            if isinstance(trace, NavierStokesElement.U):
                raise ValueError('a Navier-Stokes element has no shift with '
                                 'the equation so far')

            if not (isinstance(source, Derivatives) or callable(source)):
                raise TypeError('the source must be derivatives or a function '
                                'of the points')

            if patch.refined:
                raise TypeError('a refined patch takes no shift with the '
                                'equation so far')

        positions = np.array(projection.positions)

        self._trace = trace
        self._patch = patch
        self._quadrature = quadrature
        self._projection = projection
        self._order = order
        self._penalty = float(penalty)
        self._symmetric = bool(symmetric)
        self._test_pressure = bool(test_pressure)
        self._source = source
        self._center = (_cpp.ShiftCenter.surrogate if center == 'surrogate'
                        else _cpp.ShiftCenter.boundary)
        self._values = _values(positions, values, trace._shape)

        # Rewritten with the equation, the assembly combines derivatives of
        # the order of the series about the center, of the pressure too for
        # the velocity, and the data imposed at the points add to the values
        # the terms of the source there, a component per row
        if source is None:
            self._imposed = self._values
        else:
            if isinstance(trace, StokesElement.U):
                shift = _cpp.stokes_shift(
                    patch=patch._cpp_object, projection=projection,
                    order=order, viscosity=trace._element.viscosity,
                    center=self._center)
                projection.coupled_weights = list(shift.pressure_weights)
            else:
                shift = _cpp.poisson_shift(
                    patch=patch._cpp_object, projection=projection,
                    order=order, center=self._center)

            projection.shift_weights = shift.weights
            projection.shift_center = self._center

            weights = np.array(shift.source_weights)
            self._source_part = np.sum(
                weights[:, :, None] * self._source_derivatives(), axis=1).T
            self._imposed = self._values + self._source_part

    @property
    def trace(
        self,
    ) -> PoissonElement.U | StokesElement.U | ElasticityElement.U:
        """The trace whose values are imposed."""
        return self._trace

    @property
    def patch(self) -> PlanarPatch:
        """The background patch, whose cells the faces separate."""
        return self._patch

    @property
    def num_faces(self) -> int:
        """Number of faces between cells whose weights may jump."""
        return self._quadrature.num_faces

    @property
    def values(self) -> npt.NDArray[np.float64]:
        """Values at the closest point of each face point, of shape
        `(num_points,)`, or `(num_points, 2)` for a vector. They are set
        as at initialization, by their values or by a function of the
        closest points."""
        return _given(self._values, self._trace._shape)

    @values.setter
    def values(
        self,
        values: (npt.ArrayLike
                 | Callable[[npt.NDArray[np.float64]], npt.ArrayLike]),
    ) -> None:
        self._values[...] = _values(np.array(self._projection.positions),
                                    values, self._trace._shape)

        # The form reads the imposed data where they lie
        if self._source is not None:
            self._imposed[...] = self._values + self._source_part

    @property
    def penalty(self) -> float:
        """The penalty."""
        return self._penalty

    @property
    def symmetric(self) -> bool:
        """Whether the method is symmetric, rather than skew-symmetric."""
        return self._symmetric

    @property
    def test_pressure(self) -> bool:
        """Whether the pressure functions take part in the test side."""
        return self._test_pressure

    def _source_derivatives(self) -> npt.NDArray[np.float64]:
        """Cartesian derivatives of the source at the closest points, or at
        the face points from the surrogate, of the order of the series less
        two, given or of its interpolant in the basis of the patch, of shape
        `(num_points, num_terms, num_components)`."""
        positions = np.array(self._projection.positions
                             if self._center == _cpp.ShiftCenter.boundary
                             else self._projection.points)
        order = self._order - 2
        shape = self._trace._shape

        if isinstance(self._source, Derivatives):
            derivatives = self._source._at(positions, order, shape)
        elif order < 0:
            # Below order two the series takes no source
            derivatives = np.zeros((len(positions), 0, *shape))
        else:
            # Each component interpolated on its own
            patch = self._patch._cpp_object
            nodes = np.array(_cpp.interpolation_points(patch=patch))
            derivatives = np.stack(
                [np.array(_cpp.interpolated_derivs(
                    patch=patch, values=component, points=positions,
                    order=order))
                 for component in _values(nodes, self._source, shape)],
                axis=2)

        return derivatives.reshape(len(positions), derivatives.shape[1],
                                   math.prod(shape))

    def _add_to(self, form: _cpp.Form2d | _cpp.THBForm2d,
                cell_weights: npt.NDArray[np.float64]) -> None:
        """Add the integral of the condition to the compiled form of a planar
        problem, assembled with its faces coupled, with the weights of the
        cells. The form reads the imposed data and weights where they
        lie."""
        patch = self._patch
        test_traces, test_fluxes = _test_side(self._trace, patch,
                                              self._test_pressure,
                                              self._symmetric)

        for trace, flux, test_trace, test_flux, values in zip(
                self._trace._cpp_traces(patch), self._trace._cpp_fluxes(patch),
                test_traces, test_fluxes, self._imposed):
            condition = patch._cpp_class('SkeletonNitscheCondition2d')(
                trace, flux, test_trace, test_flux, self._penalty,
                self._symmetric)
            form.add_skeleton_integral(condition, self._quadrature,
                                       self._projection, self._order, values,
                                       cell_weights)

    def __repr__(self) -> str:
        skew = '' if self._symmetric else ', symmetric=False'
        pressure = '' if self._test_pressure else ', test_pressure=False'
        return (f'SkeletonNitscheCondition({self._trace!r}, '
                f'penalty={self._penalty}{skew}{pressure})')


class SkeletonMultiplierCondition:
    """The velocity of a fluid imposed across the faces of a patch where the
    weights of the cells jump, its normal component through Lagrange
    multipliers on the boundary and its tangential one by Nitsche's
    method."""

    def __init__(
        self,
        trace: StokesElement.U,
        patch: PlanarPatch,
        cell_types: Sequence[CellType],
        boundary: Boundary,
        values: (npt.ArrayLike
                 | Callable[[npt.NDArray[np.float64]], npt.ArrayLike]),
        penalty: float,
        *,
        order: int | None = None,
        degree: int | None = None,
        elements: int | Sequence[int] | None = None,
        symmetric: bool = True,
        num_points: int | None = None,
        pin: bool = True,
        stabilization: float = 0.,
    ) -> None:
        """Initialize the condition imposing the velocity of a fluid.

        The counterpart of `LagrangeMultiplierCondition` in the generalized
        shifted boundary method, whose volume terms, weighted by the
        fractions of the cells, leave their boundary terms on the faces
        where the weights jump. The multipliers are B-splines in the
        parameter of each face of the boundary, but integrated on those
        faces, as `SkeletonNitscheCondition` is, each face point reading
        them at its closest point on the boundary. So they stay the same
        however the boundary moves through the cells. They stand for the
        pressure on the boundary, which the Taylor series of the pressure
        carries to each face point, and impose the normal component of the
        velocity expanded to the closest points, while its tangential
        component takes Nitsche's penalty and adjoint term. Nothing is
        tested by the pressure functions, so that a divergence-conforming
        velocity stays free of divergence. Solved, the multipliers are the
        pressure on the boundary.

        The multipliers must be coarser than the cells for the problem to
        be stable, and every one must be read at a closest point. A moving
        boundary keeps them by giving the same `elements` at every step.
        On a face that is a closed curve, its ends meeting, the multipliers
        wrap around, smooth where it closes.

        On a divergence-conforming velocity, which the continuity equations
        keep free of divergence in every cell, the constant multiplier of a
        closed loop of faces would test the net flux through it a second
        time, and leave the level of the multipliers loose. Pinned, as by
        default, each loop of the boundary, its faces joined end to end,
        tests the velocity with its multipliers less their shares of the
        constant, and its last multiplier ties their level to the pressure
        at the closest points instead. Every face must then lie on a loop.
        Leave the pin off for an open boundary, or with a ghost penalty on
        the pressure, which leaves the velocity some divergence.

        Stabilized, each row of a multiplier but the pinned ones also tests
        what the multipliers stand for: it subtracts γ |j| h (λ − p) / μ,
        integrated against its test function over the faces, with γ the
        stabilization, j the jump of the weights, h the size of the cells
        at each point, p the pressure expanded to the closest points and μ
        the viscosity. The term vanishes on the exact flow, whose pressure
        the multipliers are, and leaves the continuity equations as they
        are. It keeps the saddle point stable on multipliers as fine as the
        cells, and unpinned, it fixes their level itself.

        Args:
            trace: The velocity u of a `StokesElement`, Galerkin or
                stabilized.
            patch: The background patch, a planar patch with an affine map
                or that of a disk, whose elements are the cells.
            cell_types: The type of each element of the patch, with the
                first direction running fastest.
            boundary: The true boundary, made of curves in the plane of the
                patch.
            values: The velocity imposed at the closest point of each face
                point, of shape `(num_points, 2)`, or a function that takes
                those closest points and returns it.
            penalty: Nitsche's penalty on the tangential velocity, which the
                size of the cells scales, positive for the symmetric method
                and non-negative for the skew-symmetric one.
            order: Total order of the Taylor series to the closest points,
                nonnegative. Without it, the highest degree of the patch.
            degree: Degree of the multipliers, nonnegative. Without it, the
                highest degree of the patch, that of the pressure.
            elements: Number of elements of the multipliers on each face,
                positive, one for every face or one per face. Without it,
                one per two cells of the patch the face crosses, and at
                least one.
            symmetric: Whether the adjoint term of the tangential velocity
                is that of the symmetric method, rather than the
                skew-symmetric one.
            num_points: The Gauss points on each face, positive. Without
                them, one more than the highest degree of the patch.
            pin: Whether each loop of the boundary ties the level of its
                multipliers to the pressure.
            stabilization: The coefficient γ of the stabilization of the
                multipliers, dimensionless and non-negative, zero to leave
                it out.

        Raises:
            TypeError: If the trace is not the velocity of a fluid, if the
                patch is not a planar patch, or if the boundary is not a
                boundary.
            ValueError: If there is not one cell type per element, if the
                map of the patch is neither affine nor that of a disk, if the
                number of points is not positive, if the values are not the
                velocity at each point, if the penalty is negative, or zero
                for the symmetric method, if the order or the degree is
                negative, if the elements are not positive or not one per
                face, if a closed face has no more elements than the degree,
                if a multiplier is read at no closest point, if, pinned, a
                face does not lie on a loop, or if the stabilization is
                negative.
        """
        if not isinstance(trace, StokesElement.U):
            raise TypeError('the trace must be the velocity of a fluid')

        quadrature, projection = _jump_faces(patch, cell_types, boundary,
                                             num_points)

        # Only the symmetric method needs a penalty to be stable
        if symmetric and not penalty > 0.:
            raise ValueError('the penalty must be positive')

        if not penalty >= 0.:
            raise ValueError('the penalty must be non-negative')

        if not stabilization >= 0.:
            raise ValueError('the stabilization must be non-negative')

        if order is None:
            order = max(patch.degrees)

        if order < 0:
            raise ValueError('the order must be non-negative')

        if degree is None:
            degree = max(patch.degrees)

        # The cells each face crosses, which the points of a quadrature of
        # the boundary tell, and the faces that wrap around
        closed, loops = _loops(boundary)
        self._degree = int(degree)
        self._elements, bases = _multiplier_bases(
            QuadratureBoundary(patch, boundary, 1), self._degree, elements,
            periodic=closed)

        if pin and loops is None:
            raise ValueError('every face must lie on a loop to pin the '
                             'multipliers')

        self._trace = trace
        self._patch = patch
        self._quadrature = quadrature
        self._projection = projection
        self._penalty = float(penalty)
        self._symmetric = bool(symmetric)
        self._pin = bool(pin)
        self._stabilization = float(stabilization)
        self._values = _values(np.array(projection.positions), values,
                               trace._shape)

        self._cpp_conditions = [patch._cpp_class(
            'SkeletonMultiplierCondition2d')(
            trace._cpp_traces(patch),
            trace._cpp_fluxes(patch, pressure=0.),
            trace._element.p._cpp_traces(patch)[0], bases, quadrature,
            projection, int(order), self._penalty, self._symmetric,
            periodic=closed, loops=loops if self._pin else [],
            stabilization=self._stabilization / trace._element.viscosity)]

        # Coefficients of the multipliers, which a solve sets
        self._coefficients: list[npt.NDArray[np.float64]] | None = None

    @property
    def trace(self) -> StokesElement.U:
        """The velocity imposed."""
        return self._trace

    @property
    def patch(self) -> PlanarPatch:
        """The background patch, whose cells the faces separate."""
        return self._patch

    @property
    def num_faces(self) -> int:
        """Number of faces between cells whose weights may jump."""
        return self._quadrature.num_faces

    @property
    def values(self) -> npt.NDArray[np.float64]:
        """Velocity at the closest point of each face point, of shape
        `(num_points, 2)`. It is set as at initialization, by its values or
        by a function of the closest points."""
        return _given(self._values, self._trace._shape)

    @values.setter
    def values(
        self,
        values: (npt.ArrayLike
                 | Callable[[npt.NDArray[np.float64]], npt.ArrayLike]),
    ) -> None:
        self._values[...] = _values(np.array(self._projection.positions),
                                    values, self._trace._shape)

    @property
    def penalty(self) -> float:
        """Nitsche's penalty on the tangential velocity."""
        return self._penalty

    @property
    def symmetric(self) -> bool:
        """Whether the adjoint term is that of the symmetric method."""
        return self._symmetric

    @property
    def degree(self) -> int:
        """Degree of the multipliers."""
        return self._degree

    @property
    def elements(self) -> tuple[int, ...]:
        """Number of elements of the multipliers on each face."""
        return self._elements

    @property
    def pin(self) -> bool:
        """Whether each loop of the boundary ties the level of its
        multipliers to the pressure."""
        return self._pin

    @property
    def stabilization(self) -> float:
        """Coefficient of the stabilization of the multipliers."""
        return self._stabilization

    @property
    def closest_points(self) -> npt.NDArray[np.float64]:
        """Closest point on the boundary of each face point, where the
        values and the multipliers apply, of shape `(num_points, 2)`."""
        return np.array(self._projection.positions)

    @property
    def multipliers(self) -> npt.NDArray[np.float64] | None:
        """Values of the multipliers at the closest point of each face point,
        of shape `(num_points,)`, once a problem has solved for them, or
        `None` before."""
        if self._coefficients is None:
            return None

        return self._cpp_conditions[0].values(self._coefficients[0])

    def _add_to(self, form: _cpp.Form2d | _cpp.THBForm2d,
                cell_weights: npt.NDArray[np.float64]) -> None:
        """Add the integral of the condition to the compiled form of a planar
        problem, assembled with its faces coupled, with the weights of the
        cells. The form reads the velocity, a column per component, and the
        weights where they lie. Its assembler must number the
        multipliers."""
        form.add_multiplier_integral(self._cpp_conditions[0], self._values.T,
                                     cell_weights)

    def __repr__(self) -> str:
        skew = '' if self._symmetric else ', symmetric=False'
        loose = '' if self._pin else ', pin=False'
        stabilized = (f', stabilization={self._stabilization}'
                      if self._stabilization else '')
        return (f'SkeletonMultiplierCondition({self._trace!r}, '
                f'penalty={self._penalty}, degree={self._degree}{skew}'
                f'{loose}{stabilized})')


def _check_test_pressure(
    trace: PoissonElement.U | StokesElement.U | ElasticityElement.U,
    test_pressure: bool,
) -> None:
    """Check that a test side leaving out the pressure has one to leave
    out, as only the velocity of a fluid does."""
    if not test_pressure and not isinstance(trace, StokesElement.U):
        raise ValueError('only the velocity of a fluid has a pressure to '
                         'leave out')


def _test_side(
    trace: PoissonElement.U | StokesElement.U | ElasticityElement.U,
    patch: PlanarPatch,
    test_pressure: bool,
    symmetric: bool,
) -> tuple[list[_cpp.Trace2d], list[_cpp.Flux2d]]:
    """Compiled traces and fluxes of the test functions of a condition on a
    patch, those of its trace, less the pressure unless `test_pressure`.

    The saddle point of a fluid is symmetric, −(p, div v) and −(q, div u), so
    its adjoint must pair the pressure q with the normal velocity as the
    boundary term pairs the velocity with p, in either method: the
    skew-symmetric one, whose adjoint takes the opposite sign, tests with
    the traction of the pressure negated, σ(v, −q) n."""
    if not test_pressure:
        return (trace._cpp_traces(patch, pressure=False),
                trace._cpp_fluxes(patch, pressure=0.))

    if isinstance(trace, StokesElement.U) and not symmetric:
        return trace._cpp_traces(patch), trace._cpp_fluxes(patch, pressure=-1.)

    return trace._cpp_traces(patch), trace._cpp_fluxes(patch)


def _add_along(
    form: _cpp.Form2d | _cpp.THBForm2d,
    condition: (_cpp.PenaltyCondition2d | _cpp.NitscheCondition2d
                | _cpp.THBPenaltyCondition2d | _cpp.THBNitscheCondition2d),
    quadrature: QuadratureBoundary,
    values: npt.NDArray[np.float64],
) -> None:
    """Add the integral of a compiled condition along a boundary quadrature
    to a compiled form, shifted along the projection of a shifted
    quadrature."""
    if quadrature._projection is None:
        form.add_boundary_integral(condition, quadrature._cpp_object, values)
    else:
        form.add_boundary_integral(condition, quadrature._cpp_object,
                                   quadrature._projection, quadrature.order,
                                   values)


def _jump_faces(
    patch: PlanarPatch,
    cell_types: Sequence[CellType],
    boundary: Boundary,
    num_points: int | None,
) -> tuple[_cpp.QuadratureSkeleton2d, _cpp.BoundaryProjection2d]:
    """Quadrature of the faces between cells whose weights may jump, those
    between cells of different types or between two cut cells, and its
    points projected onto the boundary, checked as the conditions across
    faces document. Without a number of points, one more than the highest
    degree of the patch."""
    if not isinstance(patch, PlanarPatch):
        raise TypeError('the patch must be a planar patch')

    if not isinstance(boundary, Boundary):
        raise TypeError('the boundary must be a boundary')

    cell_types = list(cell_types)
    num_elements = patch.grid.num_elements

    if len(cell_types) != num_elements:
        raise ValueError('there must be one cell type per cell')

    if num_points is None:
        num_points = max(patch.degrees) + 1

    if num_points < 1:
        raise ValueError('the number of points must be positive')

    faces = _cpp.jump_faces(
        patch=patch._cpp_object,
        classification=_cpp.CellClassification2d(cell_types))
    quadrature = _cpp.QuadratureSkeleton2d(
        patch=patch._cpp_object, faces=faces, num_points=num_points)
    projection = _cpp.project_closest_points(
        patch=patch._cpp_object, boundary=boundary._cpp_object,
        points=quadrature.points)

    return quadrature, projection


def _multiplier_bases(
    quadrature: QuadratureBoundary,
    degree: int,
    elements: int | Sequence[int] | None,
    periodic: Sequence[bool] | None = None,
) -> tuple[tuple[int, ...], list[_cpp.BSpline]]:
    """Number of elements and basis of the multipliers of a degree on each
    face of the boundary of a quadrature, checked as the multiplier
    conditions document. Without elements, one per two cells the face
    crosses, and at least one. The basis of a periodic face extends its
    uniform spans p past each end, to wrap around."""
    faces = quadrature.boundary.faces

    if degree < 0:
        raise ValueError('the degree must be non-negative')

    if elements is None:
        elements = np.maximum(_cells_crossed(quadrature) // 2, 1)
    elif np.ndim(elements) == 0:
        elements = [elements] * len(faces)

    elements = np.asarray(elements)

    if elements.shape != (len(faces),) or np.any(elements < 1):
        raise ValueError('the elements must be positive, one for every '
                         'face or one per face')

    elements = tuple(int(count) for count in elements)

    if periodic is None:
        periodic = [False] * len(faces)

    if any(wraps and count <= degree
           for wraps, count in zip(periodic, elements)):
        raise ValueError('a closed face needs more elements than the '
                         'degree')

    # A basis on the interval of the parameter of each face, which the knot
    # vector of the face clamps, or which repeats its spans past each end
    bases = []

    for face, count, wraps in zip(faces, elements, periodic):
        knots = (np.arange(-degree, count + degree + 1) / count if wraps
                 else _uniform_knots(degree, count))
        bases.append(_cpp.BSpline(degree, face.knots[0]
                                  + (face.knots[-1] - face.knots[0])
                                  * knots))

    return elements, bases


def _loops(boundary: Boundary) -> tuple[list[bool], list[list[int]] | None]:
    """Whether each face of a boundary is a closed curve, and the faces of
    each closed loop of the boundary, joined end to end in either
    direction, or `None` if a face lies on none. The faces are clamped, so
    their ends are their first and last control points."""
    faces = boundary.faces
    ends = np.array([[face.control_points[0], face.control_points[-1]]
                     for face in faces])
    extent = np.ptp(np.concatenate([face.control_points for face in faces]),
                    axis=0).max()
    tolerance = 1e-10 * extent

    # The distinct points where the ends of the faces lie
    points: list[npt.NDArray[np.float64]] = []
    nodes = np.empty((len(faces), 2), dtype=int)

    for face, pair in enumerate(ends):
        for end, point in enumerate(pair):
            near = [index for index, other in enumerate(points)
                    if np.linalg.norm(point - other) <= tolerance]

            if not near:
                points.append(point)
                near = [len(points) - 1]

            nodes[face, end] = near[0]

    closed = [bool(first == last) for first, last in nodes]

    # Each point of a loop joins two ends
    if np.any(np.bincount(nodes.ravel(), minlength=len(points)) != 2):
        return closed, None

    # The faces reached from each face through their shared points
    loop_of = [-1] * len(faces)
    loops: list[list[int]] = []

    for start in range(len(faces)):
        if loop_of[start] >= 0:
            continue

        loop = [start]
        loop_of[start] = len(loops)

        for face in loop:
            for other in range(len(faces)):
                if loop_of[other] < 0 and np.isin(nodes[other],
                                                  nodes[face]).any():
                    loop_of[other] = len(loops)
                    loop.append(other)

        loops.append(sorted(loop))

    return closed, loops


def _cells_crossed(
    quadrature: QuadratureBoundary,
) -> npt.NDArray[np.int_]:
    """Number of cells of the patch each face of the boundary of a
    quadrature crosses, those holding its points, which lie inside the
    cells, the active elements of a refined patch."""
    points = quadrature._cpp_object.points
    faces = quadrature.faces
    patch = quadrature.patch
    counts = []

    if patch.refined:
        # The active element whose box holds each point, face by face so
        # as to compare the points of one face alone with every box
        bounds = patch.grid.bounds

        for face in range(len(quadrature.boundary.faces)):
            held = points[faces == face][:, None, :]
            inside = np.all((held >= bounds[None, :, 0])
                            & (held <= bounds[None, :, 1]), axis=2)
            counts.append(len(np.unique(np.argmax(inside, axis=1))))

        return np.array(counts)

    breaks = [np.unique(knots) for knots in patch.knots]
    index = [np.searchsorted(values, points[:, direction])
             for direction, values in enumerate(breaks)]
    cells = index[0] + len(breaks[0]) * index[1]

    return np.array([len(np.unique(cells[faces == face]))
                     for face in range(len(quadrature.boundary.faces))])


def _values(
    points: npt.NDArray[np.float64],
    values: (npt.ArrayLike
             | Callable[[npt.NDArray[np.float64]], npt.ArrayLike]),
    shape: tuple[int, ...],
) -> npt.NDArray[np.float64]:
    """Values of a condition at the points where they apply, such as the
    closest points of a shifted quadrature, given at them or as a function
    of them, checked to be of the shape of the trace at each point. They are
    stored a component per row, each contiguous, as a compiled form reads
    them where they lie."""
    if callable(values):
        values = values(points)

    values = np.asarray(values, dtype=np.float64)

    if values.shape != (len(points), *shape):
        raise ValueError('the values must be those of the trace at each '
                         'point')

    return np.ascontiguousarray(values.reshape(len(points), -1).T)


def _given(
    values: npt.NDArray[np.float64],
    shape: tuple[int, ...],
) -> npt.NDArray[np.float64]:
    """Copy of the stored values of a condition, of shape
    `(num_points, *shape)` as they were given."""
    return values.T.reshape(-1, *shape).copy()
