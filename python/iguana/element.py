# Copyright (c) 2026 Mario Caballero
# SPDX-License-Identifier: MIT

"""Elements, the physics of a problem on the elements of a patch

An element states the problem to solve. It holds the physics alone, so that
one element serves any space, and a problem builds the compiled element that
matches the patch of the space. Its unknowns take the components of one
field, as many as the block size of the space, or a field each of a mixed
space, and its traces give one value or several per point, as many as the
components they hold.
"""

from __future__ import annotations

from iguana import cpp as _cpp
from iguana.patch import PlanarPatch


class PoissonElement:
    """Element of the Poisson problem, −Δu = f, on a planar patch. Its only
    trace is the field u, the flux being natural."""

    # A scalar field, with a source of one value per point, and no pressure
    _num_unknowns = 1
    _source_shape: tuple[int, ...] = ()
    _pressure_component: int | None = None

    class U:
        """Trace of the field u of the Poisson problem, on which a condition
        imposes values, one per point."""

        _shape: tuple[int, ...] = ()

        def _cpp_traces(
            self,
            patch: PlanarPatch,
        ) -> list[_cpp.PoissonElement2d.U | _cpp.THBPoissonElement2d.U]:
            """The compiled trace on a planar patch, the only one boundaries
            lie in so far, the one component of the field."""
            return [patch._cpp_class('PoissonElement2d').U()]

        def _cpp_fluxes(
            self,
            patch: PlanarPatch,
        ) -> list[_cpp.PoissonElement2d.Q | _cpp.THBPoissonElement2d.Q]:
            """The compiled flux conjugate to the trace, the normal
            derivative of u, which Nitsche's method pairs with it."""
            return [patch._cpp_class('PoissonElement2d').Q()]

        def _ghost_scaling(self) -> tuple[float, int]:
            """Factor of the penalty and extra powers of the size of the
            cells of a ghost penalty on the trace, none for the field."""
            return 1., 0

        def __repr__(self) -> str:
            return 'PoissonElement.U()'

    @property
    def u(self) -> PoissonElement.U:
        """Trace of the field u, on which a condition imposes values."""
        return PoissonElement.U()

    def _cpp_element(
        self,
        patch: PlanarPatch,
    ) -> _cpp.PoissonElement2d | _cpp.THBPoissonElement2d:
        """The compiled element on a planar patch, the only one problems
        lie on so far."""
        return patch._cpp_class('PoissonElement2d')()

    def __repr__(self) -> str:
        return 'PoissonElement()'


class StokesElement:
    """Element of the Stokes problem of an incompressible viscous fluid on a
    planar patch, −div(2μ ε(u)) + ∇p = f and div u = 0. Its unknowns are
    the two components of the velocity followed by the pressure, the three
    components of one field or a field each of a mixed space, its source is
    the body force, of two values per point, and its traces the velocity
    and the pressure. Without a stabilization it is the Galerkin element,
    whose velocity and pressure need a stable pair of spaces, such as the
    divergence-conforming space of `MixedFunctionSpace`. With one, they may
    share the functions of one space."""

    # The velocity and the pressure, its last unknown, with a body force of
    # two values per point
    _num_unknowns = 3
    _source_shape: tuple[int, ...] = (2,)
    _pressure_component: int | None = 2

    class U:
        """Trace of the velocity u of the Stokes problem, on which a
        condition imposes values such as no slip, two per point."""

        _shape: tuple[int, ...] = (2,)

        def __init__(self, element: StokesElement) -> None:
            """Initialize the trace of the velocity of an element.

            Args:
                element: The element of the fluid, whose viscosity the
                    traction conjugate to the trace takes.
            """
            self._element = element

        def _cpp_traces(
            self,
            patch: PlanarPatch,
            pressure: bool = True,
        ) -> list[_cpp.StokesElement2d.U | _cpp.THBStokesElement2d.U]:
            """The compiled traces of the components of the velocity on a
            planar patch, without the pressure gradient of a shift with the
            equation unless `pressure`."""
            element = patch._cpp_class('StokesElement2d')

            return [element.U(component, pressure) for component in (0, 1)]

        def _cpp_fluxes(
            self,
            patch: PlanarPatch,
            pressure: float = 1.,
        ) -> list[_cpp.StokesElement2d.T | _cpp.THBStokesElement2d.T]:
            """The compiled fluxes conjugate to the traces, the components of
            the traction, which Nitsche's method pairs with them, with the
            pressure times `pressure`: one for the traction, zero without
            the pressure and minus one for σ(u, −p) n."""
            element = patch._cpp_class('StokesElement2d')
            viscosity = self._element.viscosity

            return [element.T(viscosity, component, pressure)
                    for component in (0, 1)]

        def _ghost_scaling(self) -> tuple[float, int]:
            """Factor of the penalty and extra powers of the size of the
            cells of a ghost penalty on the trace, the viscosity for the
            velocity."""
            return self._element.viscosity, 0

        def __repr__(self) -> str:
            return 'StokesElement.U()'

    class P:
        """Trace of the pressure p of the Stokes problem, which a ghost
        penalty extends beyond the fluid, one value per point."""

        _shape: tuple[int, ...] = ()

        def __init__(self, element: StokesElement) -> None:
            """Initialize the trace of the pressure of an element.

            Args:
                element: The element of the fluid, whose viscosity scales a
                    ghost penalty on the trace.
            """
            self._element = element

        def _cpp_traces(
            self,
            patch: PlanarPatch,
        ) -> list[_cpp.StokesElement2d.P | _cpp.THBStokesElement2d.P]:
            """The compiled trace of the pressure on a planar patch."""
            return [patch._cpp_class('StokesElement2d').P()]

        def _ghost_scaling(self) -> tuple[float, int]:
            """Factor of the penalty and extra powers of the size of the
            cells of a ghost penalty on the trace: negative over the
            viscosity, on the side of the pressure block of the symmetric
            form, and two more powers than for the velocity."""
            return -1. / self._element.viscosity, 2

        def __repr__(self) -> str:
            return 'StokesElement.P()'

    def __init__(self, viscosity: float,
                 stabilization: float | None = None) -> None:
        """Initialize the element of a fluid.

        A stabilization adds the residuals of the momentum equation, by
        τ_M = h² / (c μ), and of the continuity equation, by τ_C = μ, with h
        the size of the elements, c the stabilization and μ the viscosity,
        so a larger stabilization stabilizes less. Without one, the element
        keeps the Galerkin form alone.

        With the velocity imposed on the whole boundary, the pressure is
        only determined up to a constant, which the system leaves free and
        a problem fixes by its `pressure_reference`.

        Args:
            viscosity: The dynamic viscosity μ of the fluid, positive.
            stabilization: The constant c of the stabilization, positive.
                Without it, the element is the Galerkin one.

        Raises:
            ValueError: If the viscosity or a stabilization given is not
                positive.
        """
        if not viscosity > 0.:
            raise ValueError('the viscosity must be positive')

        if stabilization is not None and not stabilization > 0.:
            raise ValueError('the stabilization must be positive')

        self._viscosity = float(viscosity)
        self._stabilization = (None if stabilization is None
                               else float(stabilization))

    @property
    def viscosity(self) -> float:
        """The dynamic viscosity of the fluid."""
        return self._viscosity

    @property
    def stabilization(self) -> float | None:
        """The constant of the stabilization, none for the Galerkin
        element."""
        return self._stabilization

    @property
    def u(self) -> StokesElement.U:
        """Trace of the velocity u, on which a condition imposes values."""
        return StokesElement.U(self)

    @property
    def p(self) -> StokesElement.P:
        """Trace of the pressure p, which a ghost penalty extends."""
        return StokesElement.P(self)

    def _cpp_element(
        self,
        patch: PlanarPatch,
    ) -> (_cpp.StokesElement2d | _cpp.StokesStabilizedElement2d
          | _cpp.THBStokesElement2d | _cpp.THBStokesStabilizedElement2d):
        """The compiled element on a planar patch, the only one problems
        lie on so far."""
        if self._stabilization is None:
            return patch._cpp_class('StokesElement2d')(self._viscosity)

        return patch._cpp_class('StokesStabilizedElement2d')(
            self._viscosity, self._stabilization)

    def __repr__(self) -> str:
        if self._stabilization is None:
            return f'StokesElement(viscosity={self._viscosity})'

        return (f'StokesElement(viscosity={self._viscosity}, '
                f'stabilization={self._stabilization})')


class NavierStokesElement:
    """Element of the steady Navier-Stokes problem of an incompressible
    viscous fluid of unit density on a planar patch,
    (u · ∇)u − div(2μ ε(u)) + ∇p = f and div u = 0, which a
    `NonlinearProblem` solves by Newton's method. Its unknowns, source and
    traces are those of `StokesElement`. A streamline-upwind term
    stabilizes its convection, and its velocity and pressure need a stable
    pair of spaces, such as the divergence-conforming space of
    `MixedFunctionSpace`, unless its pressure is stabilized too, when they
    may share the functions of one space."""

    # The velocity and the pressure, its last unknown, with a body force of
    # two values per point
    _num_unknowns = 3
    _source_shape: tuple[int, ...] = (2,)
    _pressure_component: int | None = 2

    class U(StokesElement.U):
        """Trace of the velocity u of the Navier-Stokes problem, that of the
        Stokes problem, on which a condition imposes values such as no
        slip, two per point."""

        def __repr__(self) -> str:
            return 'NavierStokesElement.U()'

    class P(StokesElement.P):
        """Trace of the pressure p of the Navier-Stokes problem, that of the
        Stokes problem, which a ghost penalty extends beyond the fluid, one
        value per point."""

        def __repr__(self) -> str:
            return 'NavierStokesElement.P()'

    def __init__(self, viscosity: float, stabilization: float = 3.,
                 pressure_stabilization: bool = False,
                 streamline_upwind: bool = True) -> None:
        """Initialize the element of a fluid.

        The streamline-upwind term tests the residual of the momentum
        equation with the test functions convected by the velocity, by
        τ_M = 1 / (c μ / h² + 2 |u| / h), with h the size of the elements,
        |u| the speed, c the stabilization and μ the viscosity, so a larger
        stabilization stabilizes less. With the pressure stabilized, the
        gradients of the pressure test functions test that residual too,
        and a grad-div term the continuity equation, by τ_C = h² / (c τ_M).
        At rest, these are the stabilization of `StokesElement`.

        Without the streamline-upwind term, the element is the Galerkin
        form of the problem, which the divergence-conforming spaces keep
        stable without stabilizing, and the only one a space whose velocity
        Piola maps assembles.

        With the velocity imposed on the whole boundary, the pressure is
        only determined up to a constant, which the system leaves free and
        a problem fixes by its `pressure_reference`.

        Args:
            viscosity: The dynamic viscosity μ of the fluid, positive.
            stabilization: The constant c of the stabilization, positive.
            pressure_stabilization: Whether to stabilize the pressure and
                the divergence too, so that the velocity and the pressure
                may share the functions of one space.
            streamline_upwind: Whether to add the streamline-upwind term.

        Raises:
            ValueError: If the viscosity or the stabilization is not
                positive, or if the pressure is stabilized without the
                streamline-upwind term.
        """
        if not viscosity > 0.:
            raise ValueError('the viscosity must be positive')

        if not stabilization > 0.:
            raise ValueError('the stabilization must be positive')

        if pressure_stabilization and not streamline_upwind:
            raise ValueError('the pressure stabilization needs the '
                             'streamline-upwind term')

        self._viscosity = float(viscosity)
        self._stabilization = float(stabilization)
        self._pressure_stabilization = bool(pressure_stabilization)
        self._streamline_upwind = bool(streamline_upwind)

    @property
    def viscosity(self) -> float:
        """The dynamic viscosity of the fluid."""
        return self._viscosity

    @property
    def stabilization(self) -> float:
        """The constant of the stabilization."""
        return self._stabilization

    @property
    def pressure_stabilization(self) -> bool:
        """Whether the pressure and the divergence are stabilized too."""
        return self._pressure_stabilization

    @property
    def streamline_upwind(self) -> bool:
        """Whether the streamline-upwind term is added."""
        return self._streamline_upwind

    @property
    def u(self) -> NavierStokesElement.U:
        """Trace of the velocity u, on which a condition imposes values."""
        return NavierStokesElement.U(self)

    @property
    def p(self) -> NavierStokesElement.P:
        """Trace of the pressure p, which a ghost penalty extends."""
        return NavierStokesElement.P(self)

    def _cpp_element(
        self,
        patch: PlanarPatch,
        reaction: float = 0.,
    ) -> (_cpp.NavierStokesElement2d | _cpp.NavierStokesStabilizedElement2d
          | _cpp.THBNavierStokesElement2d
          | _cpp.THBNavierStokesStabilizedElement2d):
        """The compiled element on a planar patch, the only one problems
        lie on so far, with the reaction of a step of backward Euler, the
        inverse of the step, none for the steady problem."""
        if self._pressure_stabilization:
            return patch._cpp_class('NavierStokesStabilizedElement2d')(
                self._viscosity, self._stabilization, reaction)

        return patch._cpp_class('NavierStokesElement2d')(
            self._viscosity, self._stabilization, reaction,
            self._streamline_upwind)

    def __repr__(self) -> str:
        pressure = (', pressure_stabilization=True'
                    if self._pressure_stabilization else '')
        upwind = ('' if self._streamline_upwind
                  else ', streamline_upwind=False')

        return (f'NavierStokesElement(viscosity={self._viscosity}, '
                f'stabilization={self._stabilization}{pressure}{upwind})')


class ElasticityElement:
    """Element of an isotropic elastic solid on a planar patch, which maps its
    reference configuration. The problem chooses the theory. A `LinearProblem`
    solves linear elasticity, for small displacements, −div σ(u) = f with
    σ(u) = 2μ ε(u) + λ (div u) I. A `NonlinearProblem` solves the
    St. Venant-Kirchhoff problem, for large displacements and moderate
    strains, −div(F S) = f with F = I + ∇u, S = 2μ E + λ tr(E) I and
    E = (FᵀF − I) / 2, its body force and the data of its Neumann conditions
    per unit of reference volume and length. Its unknowns are the two
    components of the displacement, those of one field, its source is the body
    force, of two values per point, and its trace the displacement."""

    # The two components of the displacement, with a body force of two values
    # per point, and no pressure
    _num_unknowns = 2
    _source_shape: tuple[int, ...] = (2,)
    _pressure_component: int | None = None

    class U:
        """Trace of the displacement u of a solid, on which a condition
        imposes values such as a clamped side, two per point."""

        _shape: tuple[int, ...] = (2,)

        def __init__(self, element: ElasticityElement) -> None:
            """Initialize the trace of the displacement of an element.

            Args:
                element: The element of the solid, whose moduli the traction
                    conjugate to the trace takes.
            """
            self._element = element

        def _cpp_traces(
            self,
            patch: PlanarPatch,
        ) -> list[_cpp.ElasticityElement2d.U
                  | _cpp.THBElasticityElement2d.U]:
            """The compiled traces of the components of the displacement on
            a planar patch."""
            compiled = patch._cpp_class('ElasticityElement2d')

            return [compiled.U(component) for component in (0, 1)]

        def _cpp_fluxes(
            self,
            patch: PlanarPatch,
        ) -> list[_cpp.ElasticityElement2d.T
                  | _cpp.THBElasticityElement2d.T]:
            """The compiled fluxes conjugate to the traces, the components of
            the traction under small displacements, which Nitsche's method
            pairs with them."""
            compiled = patch._cpp_class('ElasticityElement2d')
            element = self._element

            return [compiled.T(element.lame, element.shear_modulus, component)
                    for component in (0, 1)]

        def __repr__(self) -> str:
            return 'ElasticityElement.U()'

    def __init__(self, young_modulus: float, poisson_ratio: float,
                 plane_stress: bool = False) -> None:
        """Initialize the element of a solid.

        The problem lies in the plane, in plane strain by default, the state
        of a solid long across the plane, or in plane stress, that of a thin
        plate. The moduli give the Lamé parameters μ = E / (2 (1 + ν)) and
        λ = E ν / ((1 + ν) (1 − 2 ν)), or λ = E ν / (1 − ν²) in plane stress.

        The mass of the element has unit density and is the matrix of a first
        derivative in time. A time step of a problem therefore does not give
        elastodynamics, whose second derivative has no time scheme yet.

        Args:
            young_modulus: Young's modulus E of the solid, positive.
            poisson_ratio: Poisson's ratio ν of the solid, above −1 and below
                1/2.
            plane_stress: Whether the solid is in plane stress, rather than
                plane strain.

        Raises:
            ValueError: If Young's modulus is not positive, or if Poisson's
                ratio is not above −1 and below 1/2.
        """
        if not young_modulus > 0.:
            raise ValueError('the Young modulus must be positive')

        if not -1. < poisson_ratio < .5:
            raise ValueError('the Poisson ratio must lie above -1 and below '
                             '1/2')

        self._young_modulus = float(young_modulus)
        self._poisson_ratio = float(poisson_ratio)
        self._plane_stress = bool(plane_stress)

    @property
    def young_modulus(self) -> float:
        """Young's modulus E of the solid."""
        return self._young_modulus

    @property
    def poisson_ratio(self) -> float:
        """Poisson's ratio ν of the solid."""
        return self._poisson_ratio

    @property
    def plane_stress(self) -> bool:
        """Whether the solid is in plane stress, rather than plane strain."""
        return self._plane_stress

    @property
    def lame(self) -> float:
        """First Lamé parameter λ of the solid, in its state in the plane."""
        young, nu = self._young_modulus, self._poisson_ratio

        if self._plane_stress:
            return young * nu / (1. - nu * nu)

        return young * nu / ((1. + nu) * (1. - 2. * nu))

    @property
    def shear_modulus(self) -> float:
        """Shear modulus μ of the solid, the second Lamé parameter."""
        return self._young_modulus / (2. * (1. + self._poisson_ratio))

    @property
    def u(self) -> ElasticityElement.U:
        """Trace of the displacement u, on which a condition imposes
        values."""
        return ElasticityElement.U(self)

    def _cpp_element(
        self,
        patch: PlanarPatch,
    ) -> _cpp.ElasticityElement2d | _cpp.THBElasticityElement2d:
        """The compiled element on a planar patch, the only one problems
        lie on so far."""
        return patch._cpp_class('ElasticityElement2d')(self.lame,
                                                       self.shear_modulus)

    def __repr__(self) -> str:
        plane_stress = ', plane_stress=True' if self._plane_stress else ''
        return (f'ElasticityElement('
                f'young_modulus={self._young_modulus}, '
                f'poisson_ratio={self._poisson_ratio}{plane_stress})')
