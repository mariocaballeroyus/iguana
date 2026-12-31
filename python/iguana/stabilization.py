# Copyright (c) 2026 Mario Caballero
# SPDX-License-Identifier: MIT

"""Stabilizations, terms that keep a discrete problem well posed

A stabilization prescribes no data: it vanishes on the exact solution and
controls the field where the problem alone leaves it loose. The ghost
penalty extends the field smoothly across the faces of the cells beyond the
physical domain, so that a space keeping every function of the background
patch stays determined, on the jumps of the derivatives across the faces or
on the polynomials of their cells. The mixed ghost penalty extends the
pressure of a fluid through the divergence of its velocity instead, which
keeps a divergence-conforming velocity divergence-free. The grad-div
penalty controls the divergence of the velocity over every cell, which the
continuity equation leaves loose on a velocity whose divergence the
pressures do not hold, such as that of a Taylor-Hood space. A problem
assembles each with the element.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from iguana import cpp as _cpp
from iguana.element import (NavierStokesElement, PoissonElement,
                            StokesElement)
from iguana.embedding import CellType
from iguana.patch import PlanarPatch
from iguana.quadrature import QuadratureDomain


# The traces a ghost penalty extends
_TRACES = (PoissonElement.U, StokesElement.U, StokesElement.P)


def _ghost_faces(
    trace: PoissonElement.U | StokesElement.U | StokesElement.P,
    patch: PlanarPatch,
    cell_types: Sequence[CellType],
    penalty: float,
    faces: str,
) -> list[int]:
    """The faces of a ghost penalty, checked as its initialization
    documents, in the numbering of the grid of the patch."""
    if not isinstance(trace, _TRACES):
        raise TypeError('the trace must be one of a Poisson or a Stokes '
                        'element')

    if not isinstance(patch, PlanarPatch):
        raise TypeError('the patch must be a planar patch')

    cell_types = list(cell_types)
    num_elements = patch.grid.num_elements

    if len(cell_types) != num_elements:
        raise ValueError('there must be one cell type per cell')

    if not penalty > 0.:
        raise ValueError('the penalty must be positive')

    if faces not in ('all', 'cut', 'outside', 'global'):
        raise ValueError('the faces must be all, cut, outside or global')

    return _cpp.ghost_faces(
        patch=patch._cpp_object,
        classification=_cpp.CellClassification2d(cell_types),
        faces=getattr(_cpp.GhostFaces, faces))


class GhostPenalty:
    """Penalty on the jumps of a trace of an element across the faces of
    the cells beyond the physical domain."""

    def __init__(
        self,
        trace: PoissonElement.U | StokesElement.U | StokesElement.P,
        patch: PlanarPatch,
        cell_types: Sequence[CellType],
        penalty: float,
        faces: str = 'all',
        normalized: bool = False,
    ) -> None:
        """Initialize the ghost penalty on a trace.

        The penalty acts on the faces between the cells of a patch whose
        volume fractions are not both one, nor one and zero: the faces of
        the cut cells and those between outside cells. On each it
        penalizes the jumps of the derivatives of the trace along the
        normal of every order that jumps there, each order l scaled by the
        size h of the cells as h^(2l - 1). Across a knot of multiplicity r
        of the space of the field, of degree p across the face, these are
        the orders p - r + 1 to p: the order p alone for splines of maximal
        continuity, and every order from one for a C^0 space, such as the
        velocity of a Taylor-Hood space. A velocity mapped by Piola mixes
        the fields of its components, whose orders it takes together. It
        vanishes on any field that is one polynomial across the faces, and
        extends the field from the physical domain over every function the
        cells beyond it keep.

        The penalty may instead act on either kind of face alone, so that
        two penalties of different strengths share the faces, such as a
        weaker one deep in the void. Without one on the faces between
        outside cells, the functions of those cells alone are left free.

        Or it may act on every interior face of the patch, a global ghost
        penalty, those between inside cells too. Its faces, and so its
        terms, are then the same wherever the boundary lies, so that a
        problem on a moving domain keeps them from one time step to the
        next, instead of switching them on and off as the boundary crosses
        the cells. Inside the physical domain it vanishes on any field that
        is one polynomial across the faces, as beyond it.

        The traces of a fluid scale the penalty as their fields need: the
        velocity by the viscosity, on each of its components, and the
        pressure by minus h^2 over the viscosity, on the side of the
        pressure block of the symmetric Stokes form, negative with a
        stabilization and zero without. The penalty given stays positive
        for every trace.

        Normalized, the penalty of each order l is divided by
        (l!)^2 (2l + 1). The term of an order on a face is then the squared
        difference over a cell between its polynomial and that of its
        neighbour extended into it, were the jump of that order the only
        one, so that on equal cells of maximal continuity it is
        `VolumeGhostPenalty` with half the penalty, whatever the degrees,
        such as those of the components of a divergence-conforming
        velocity, which differ by component and by face. So it is too on a
        field of any continuity whose derivatives of a single order jump
        across each face. Without it, the same penalty acts more strongly
        the higher the degree.

        Args:
            trace: The trace whose jumps are penalized, such as the field u
                of `PoissonElement`, or the velocity u or the pressure p of
                `StokesElement`.
            patch: The background patch, a planar patch with an affine map
                or that of a disk, whose elements are the cells.
            cell_types: The type of each element of the patch, with the
                first direction running fastest.
            penalty: The penalty, positive, which the size of the cells
                scales.
            faces: The faces it acts on: `'all'`, `'cut'`, those of the cut
                cells, `'outside'`, those between two outside cells, or
                `'global'`, every interior face.
            normalized: Whether to divide the penalty of each order l by
                (l!)^2 (2l + 1).

        Raises:
            TypeError: If the trace is not one of a Poisson or a Stokes
                element, or if the patch is not a planar patch.
            ValueError: If there is not one cell type per element, if the
                penalty is not positive, or if the faces are not all, cut,
                outside or global.
        """
        selected = _ghost_faces(trace, patch, cell_types, penalty, faces)

        self._trace = trace
        self._patch = patch
        self._penalty = float(penalty)
        self._faces = faces
        self._normalized = bool(normalized)

        # Along a face, the squared jumps are polynomials of twice the degree
        # along it, which one point more than the degree integrates exactly
        # on an affine map, for fields up to one degree above the patch, as
        # those of a divergence-conforming space
        self._quadrature = _cpp.QuadratureSkeleton2d(
            patch=patch._cpp_object, faces=selected,
            num_points=max(patch.degrees) + 2)

    @property
    def trace(self) -> PoissonElement.U | StokesElement.U | StokesElement.P:
        """The trace whose jumps are penalized."""
        return self._trace

    @property
    def patch(self) -> PlanarPatch:
        """The background patch, whose cells the faces separate."""
        return self._patch

    @property
    def num_faces(self) -> int:
        """Number of faces the penalty acts on."""
        return self._quadrature.num_faces

    @property
    def penalty(self) -> float:
        """The penalty."""
        return self._penalty

    @property
    def faces(self) -> str:
        """The faces it acts on, `'all'`, `'cut'`, `'outside'` or
        `'global'`."""
        return self._faces

    @property
    def normalized(self) -> bool:
        """Whether the penalty of each order l is divided by
        (l!)^2 (2l + 1)."""
        return self._normalized

    def _add_to(self, form: _cpp.Form2d | _cpp.THBForm2d) -> None:
        """Add the integral of the penalty to the compiled form of a planar
        problem, assembled with its faces coupled."""
        factor, scaling = self._trace._ghost_scaling()

        for trace in self._trace._cpp_traces(self._patch):
            penalty = self._patch._cpp_class('SkeletonGhostPenalty2d')(
                trace, factor * self._penalty, scaling,
                normalized=self._normalized)
            form.add_skeleton_integral(penalty, self._quadrature)

    def __repr__(self) -> str:
        faces = '' if self._faces == 'all' else f', faces={self._faces!r}'
        normalized = ', normalized=True' if self._normalized else ''
        return (f'GhostPenalty({self._trace!r}, '
                f'penalty={self._penalty}{faces}{normalized})')


class VolumeGhostPenalty:
    """Penalty on the difference between the polynomials of a trace of an
    element on the two cells of each face beyond the physical domain."""

    def __init__(
        self,
        trace: PoissonElement.U | StokesElement.U | StokesElement.P,
        patch: PlanarPatch,
        cell_types: Sequence[CellType],
        penalty: float,
        faces: str = 'all',
    ) -> None:
        """Initialize the volume ghost penalty on a trace.

        The penalty acts on the faces `GhostPenalty` acts on. On each it
        penalizes, over both of its cells, the difference between the
        polynomial of the trace on a cell and that of the other cell
        extended into it, scaled by the size h of the cells as h^-2. It
        vanishes on any field that is one polynomial across the faces, and
        needs no derivatives across them, so it holds on patches whose knots
        repeat or whose map is not affine, though a velocity mapped by Piola
        needs an affine map or that of a disk. Integrated, the polynomials
        give the scaling with the degree p the face penalty takes: with
        simple interior knots on equal cells, it is `GhostPenalty` with the
        penalty 2 / ((p!)^2 (2p + 1)) times this one.

        The traces of a fluid scale the penalty as for `GhostPenalty`, and
        it may act on either kind of face alone, or on every interior face,
        in the same way.

        Args:
            trace: The trace whose polynomials are compared, such as the
                field u of `PoissonElement`, or the velocity u or the
                pressure p of `StokesElement`.
            patch: The background patch, a planar patch, whose elements are
                the cells.
            cell_types: The type of each element of the patch, with the
                first direction running fastest.
            penalty: The penalty, positive, which the size of the cells
                scales.
            faces: The faces it acts on: `'all'`, `'cut'`, those of the cut
                cells, `'outside'`, those between two outside cells, or
                `'global'`, every interior face.

        Raises:
            TypeError: If the trace is not one of a Poisson or a Stokes
                element, or if the patch is not a planar patch.
            ValueError: If there is not one cell type per element, if the
                penalty is not positive, or if the faces are not all, cut,
                outside or global.
        """
        selected = _ghost_faces(trace, patch, cell_types, penalty, faces)

        self._trace = trace
        self._patch = patch
        self._penalty = float(penalty)
        self._faces = faces

        # Only the cells of the faces matter, so one point per face
        self._faces_quadrature = _cpp.QuadratureSkeleton2d(
            patch=patch._cpp_object, faces=selected, num_points=1)

        # On a cell, the squared difference of two polynomials has twice
        # their degree along each direction, which one point more than the
        # degree integrates exactly on an affine map, for fields up to one
        # degree above the patch, as those of a divergence-conforming space
        self._cells = QuadratureDomain(patch)
        self._cells.fill_gauss_legendre(CellType.inside,
                                        max(patch.degrees) + 2)

    @property
    def trace(self) -> PoissonElement.U | StokesElement.U | StokesElement.P:
        """The trace whose polynomials are compared."""
        return self._trace

    @property
    def patch(self) -> PlanarPatch:
        """The background patch, whose cells the faces separate."""
        return self._patch

    @property
    def num_faces(self) -> int:
        """Number of faces the penalty acts on."""
        return self._faces_quadrature.num_faces

    @property
    def penalty(self) -> float:
        """The penalty."""
        return self._penalty

    @property
    def faces(self) -> str:
        """The faces it acts on, `'all'`, `'cut'`, `'outside'` or
        `'global'`."""
        return self._faces

    def _add_to(self, form: _cpp.Form2d | _cpp.THBForm2d) -> None:
        """Add the integral of the penalty to the compiled form of a planar
        problem, assembled with its faces coupled."""
        factor, scaling = self._trace._ghost_scaling()

        for trace in self._trace._cpp_traces(self._patch):
            penalty = self._patch._cpp_class('VolumeGhostPenalty2d')(
                trace, factor * self._penalty, scaling)
            form.add_skeleton_integral(penalty, self._faces_quadrature,
                                       self._cells._cpp_object)

    def __repr__(self) -> str:
        faces = '' if self._faces == 'all' else f', faces={self._faces!r}'
        return (f'VolumeGhostPenalty({self._trace!r}, '
                f'penalty={self._penalty}{faces})')


class MixedGhostPenalty:
    """Penalty pairing the jumps of the divergence of the velocity of a
    fluid with those of its pressure across the faces of the cells beyond
    the physical domain."""

    def __init__(
        self,
        element: StokesElement | NavierStokesElement,
        patch: PlanarPatch,
        cell_types: Sequence[CellType],
        penalty: float,
        faces: str = 'all',
    ) -> None:
        """Initialize the mixed ghost penalty of a fluid.

        The penalty acts on the faces `GhostPenalty` acts on. On each it
        pairs the jumps of the derivatives along the normal of the
        divergence of the velocity and of the pressure, of the order k of
        the degree of the pressure across the face, the only ones that jump
        for splines of maximal continuity, scaled by the size h of the
        cells as h^(2k + 1). As the divergence and the pressure pair in the
        Stokes form, it adds both pairings with a minus sign: the trial
        divergence with the test pressure, and the test divergence with
        the trial pressure.

        It extends the pressure beyond the physical domain in place of a
        `GhostPenalty` on it, while the pressure functions still test the
        divergence alone. On the divergence-conforming space of
        `MixedFunctionSpace`, whose divergence lies in the pressure space,
        the continuity equations then keep the velocity divergence-free in
        every cell, those beyond the physical domain included, which a
        ghost penalty on the pressure breaks. The velocity still needs a
        `GhostPenalty` of its own.

        The patch must have an affine map whose linear part is diagonal, so
        that the derivatives along its directions add up to the divergence,
        unless the space maps the velocity by Piola, whose divergence it
        pairs on any affine map or that of a disk. The space must have a
        field for each component of the velocity and one for the pressure,
        each with simple interior knots, which its problem rejects when it
        solves.

        Args:
            element: The Stokes or Navier-Stokes element of the fluid,
                whose velocity u and pressure p the penalty pairs.
            patch: The background patch, a planar patch with an affine map
                whose linear part is diagonal, or any affine map or that of a
                disk for a velocity mapped by Piola, whose elements are the
                cells.
            cell_types: The type of each element of the patch, with the
                first direction running fastest.
            penalty: The penalty, positive, which the size of the cells
                scales.
            faces: The faces it acts on: `'all'`, `'cut'`, those of the cut
                cells, `'outside'`, those between two outside cells, or
                `'global'`, every interior face.

        Raises:
            TypeError: If the element is neither a Stokes nor a
                Navier-Stokes element, or if the patch is not a planar patch.
            ValueError: If there is not one cell type per element, if the
                penalty is not positive, or if the faces are not all, cut,
                outside or global.
        """
        if not isinstance(element, (StokesElement, NavierStokesElement)):
            raise TypeError('the element must be a Stokes or a Navier-Stokes '
                            'element')

        selected = _ghost_faces(element.p, patch, cell_types, penalty, faces)

        self._element = element
        self._patch = patch
        self._penalty = float(penalty)
        self._faces = faces

        # Along a face, the products of the jumps are polynomials of twice
        # the degree along it, which one point more than the degree
        # integrates exactly on an affine map, for fields up to one degree
        # above the patch, as those of a divergence-conforming space
        self._quadrature = _cpp.QuadratureSkeleton2d(
            patch=patch._cpp_object, faces=selected,
            num_points=max(patch.degrees) + 2)

    @property
    def element(self) -> StokesElement | NavierStokesElement:
        """The Stokes or Navier-Stokes element of the fluid."""
        return self._element

    @property
    def patch(self) -> PlanarPatch:
        """The background patch, whose cells the faces separate."""
        return self._patch

    @property
    def num_faces(self) -> int:
        """Number of faces the penalty acts on."""
        return self._quadrature.num_faces

    @property
    def penalty(self) -> float:
        """The penalty."""
        return self._penalty

    @property
    def faces(self) -> str:
        """The faces it acts on, `'all'`, `'cut'`, `'outside'` or
        `'global'`."""
        return self._faces

    def _add_to(self, form: _cpp.Form2d | _cpp.THBForm2d) -> None:
        """Add the integral of the penalty to the compiled form of a planar
        problem, assembled with its faces coupled."""
        penalty = self._patch._cpp_class('SkeletonMixedGhostPenalty2d')(
            self._penalty)
        form.add_skeleton_integral(penalty, self._quadrature)

    def __repr__(self) -> str:
        faces = '' if self._faces == 'all' else f', faces={self._faces!r}'
        return (f'MixedGhostPenalty({self._element!r}, '
                f'penalty={self._penalty}{faces})')


class GradDivPenalty:
    """Penalty on the divergence of the velocity of a fluid over every cell
    of its patch, the grad-div stabilization."""

    def __init__(
        self,
        trace: StokesElement.U | NavierStokesElement.U,
        patch: PlanarPatch,
        penalty: float,
    ) -> None:
        """Initialize the grad-div penalty on the velocity of a fluid.

        The penalty adds β (div u, div v) to the momentum equations, with
        the penalty β as given, unscaled by the viscosity or by the size of
        the cells, such as β = 100 μ. It vanishes on a divergence-free
        velocity and controls the divergence that the continuity equation
        leaves to a velocity whose divergence does not lie in the pressure
        space, as that of a Taylor-Hood space. On a space whose solution is
        divergence-free at every point, such as the divergence-conforming
        space with its velocity mapped by Piola, it leaves the solution as
        it is.

        It acts on every cell of the patch with weight one, those beyond
        the physical domain included, whatever the cell weights of the
        problem, and couples no faces. The divergence is that in physical
        space, which couples the components of the velocity through the
        gradients of the map. Its quadrature has one Gauss point more per
        direction than the degree of a velocity one degree above the patch,
        which integrates the penalty exactly on an affine map.

        Args:
            trace: The velocity u of the Stokes or Navier-Stokes element of
                the fluid, such as `fluid.u`.
            patch: The background patch, a planar patch, whose elements are
                the cells.
            penalty: The penalty β, positive.

        Raises:
            TypeError: If the trace is not the velocity of a Stokes or a
                Navier-Stokes element, or if the patch is not a planar
                patch.
            ValueError: If the penalty is not positive.
        """
        if not isinstance(trace, StokesElement.U):
            raise TypeError('the trace must be the velocity of a Stokes or a '
                            'Navier-Stokes element')

        if not isinstance(patch, PlanarPatch):
            raise TypeError('the patch must be a planar patch')

        if not penalty > 0.:
            raise ValueError('the penalty must be positive')

        self._trace = trace
        self._patch = patch
        self._penalty = float(penalty)

        # The squared divergence of a velocity one degree above the patch,
        # of degree at most 2p + 2 along each direction on an affine map,
        # which p + 2 points integrate exactly
        self._quadrature = QuadratureDomain(patch)
        self._quadrature.fill_gauss_legendre(CellType.inside,
                                             max(patch.degrees) + 2)

    @property
    def trace(self) -> StokesElement.U | NavierStokesElement.U:
        """The velocity whose divergence is penalized."""
        return self._trace

    @property
    def patch(self) -> PlanarPatch:
        """The background patch, whose cells the penalty acts on."""
        return self._patch

    @property
    def penalty(self) -> float:
        """The penalty."""
        return self._penalty

    def _add_to(self, form: _cpp.Form2d | _cpp.THBForm2d) -> None:
        """Add the integral of the penalty to the compiled form of a planar
        problem, on every cell with weight one and without a source, which
        the form keeps alive with it."""
        element = self._patch._cpp_class('GradDivElement2d')(self._penalty)
        source = np.empty((self._quadrature.num_points, 0), order='F')
        cell_weights = np.ones(self._patch.grid.num_elements)
        form.add_domain_integral(element, self._quadrature._cpp_object,
                                 source, cell_weights)

    def __repr__(self) -> str:
        return f'GradDivPenalty({self._trace!r}, penalty={self._penalty})'
