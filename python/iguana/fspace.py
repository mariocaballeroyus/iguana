# Copyright (c) 2026 Mario Caballero
# SPDX-License-Identifier: MIT

"""Function spaces, the functions of a patch that carry unknowns

A function space holds the basis functions that a field is built from,
those of a patch or B-splines of other degrees or continuity on its knots,
such as the C^0 velocity of a Taylor-Hood space. The standard space gives
one degree of freedom to each function active on a cell that is not
outside the physical domain, so that a function supported on outside cells
alone carries none. A field of several components, such as the velocity
and the pressure of a fluid, gives each degree of freedom a coefficient
per component, as many as the block size of the space. A mixed space holds
several fields instead, each a function space of its own degrees, such as
the velocity and the pressure of a divergence-conforming space.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from iguana import cpp as _cpp
from iguana.embedding import CellType
from iguana.patch import PlanarPatch, SurfacePatch, VolumePatch


class FunctionSpace:
    """The standard space of a basis on the elements of a patch, one degree
    of freedom per function active on the physical domain."""

    _cpp_object: (_cpp.FunctionSpace2d | _cpp.FunctionSpace3d
                  | _cpp.NURBSFunctionSpace2d | _cpp.THBFunctionSpace2d)

    def __init__(
        self,
        patch: PlanarPatch | SurfacePatch | VolumePatch,
        cell_types: Sequence[CellType] | None = None,
        *,
        block_size: int = 1,
        degrees: Sequence[int] | None = None,
        continuity: Sequence[int] | None = None,
    ) -> None:
        """Initialize the space of a basis on the elements of a patch.

        Without degrees, the basis of the patch spans the space. With them,
        the B-splines of those degrees on the knots of the patch do: the
        interior knots keep their multiplicities and the end knots repeat
        once per degree plus one, so that each degree raised above the
        patch adds an order of continuity across its knots, as the
        components of the velocity of a divergence-conforming space take
        them. On a refined patch, the truncated hierarchical B-splines of
        those degrees on its grid do, their functions selected level by
        level by the same domains as those of the patch.

        With a continuity s along a direction, the B-splines are C^s
        across every interior knot line normal to it instead, each distinct
        interior knot repeated p - s times for the degree p there, such as
        the C^0 velocity of a Taylor-Hood space. The repeated knots add no
        elements, so the cells stay those of the patch.

        Args:
            patch: The background patch, a planar, surface or volume
                patch, whose elements carry the space.
            cell_types: The type of each element of the patch, with the
                first direction running fastest. Without them, every cell
                lies inside and every function gets a degree of freedom.
            block_size: The number of components of the field, positive,
                such as the three of `StokesElement`.
            degrees: The degree of the basis along each direction, on the
                knots of the patch, which must be open. Without them, the
                degrees of the patch.
            continuity: The order of continuity of the basis across the
                interior knots along each direction, from zero to its
                degree minus one, on a patch that is not refined. Without
                it, the interior knots keep the multiplicities of the
                patch.

        Raises:
            TypeError: If the patch is not a planar, surface or volume
                patch, or if degrees or a continuity are given for a NURBS
                patch, whose weights belong to its own basis.
            ValueError: If there is not one cell type per element, if the
                block size is not positive, if the degrees are not one
                non-negative degree per direction on open knots, or if the
                continuity is not one order per direction from zero to the
                degree minus one, or is given on a refined patch.
        """
        if isinstance(patch, VolumePatch):
            space = _cpp.FunctionSpace3d
            classification = _cpp.CellClassification3d
        elif isinstance(patch, (PlanarPatch, SurfacePatch)):
            classification = _cpp.CellClassification2d

            # A NURBS surface spans its space with its rational functions,
            # and a refined patch with its hierarchical ones
            if isinstance(patch._cpp_object, _cpp.NURBSSurfacePatch):
                space = _cpp.NURBSFunctionSpace2d
            elif isinstance(patch, PlanarPatch):
                space = patch._cpp_class('FunctionSpace2d')
            else:
                space = _cpp.FunctionSpace2d
        else:
            raise TypeError('the patch must be a planar, surface or volume '
                            'patch')

        num_elements = patch.grid.num_elements

        if cell_types is None:
            cell_types = [CellType.inside] * num_elements

        if len(cell_types) != num_elements:
            raise ValueError('there must be one cell type per cell')

        if block_size < 1:
            raise ValueError('the block size must be positive')

        if degrees is None and continuity is None:
            basis = patch._cpp_object.basis
            self._degrees = tuple(patch.degrees)
            self._knots = tuple(patch.knots)
        elif space is _cpp.NURBSFunctionSpace2d:
            raise TypeError('a NURBS patch spans its space with its own '
                            'basis')
        else:
            basis, self._degrees, self._knots = _bspline_basis(
                patch, patch.degrees if degrees is None else degrees,
                continuity)

        self._patch = patch
        self._basis = basis
        self._continuity = (None if continuity is None
                            else tuple(int(order) for order in continuity))
        self._cpp_object = space(basis, classification(list(cell_types)),
                                 int(block_size))

    @property
    def patch(self) -> PlanarPatch | SurfacePatch | VolumePatch:
        """The background patch, whose basis spans the space."""
        return self._patch

    @property
    def degrees(self) -> tuple[int, ...]:
        """Degree of the basis of the space along each direction."""
        return self._degrees

    @property
    def knots(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Knots of the basis of the space along each direction."""
        return tuple(knots.copy() for knots in self._knots)

    @property
    def block_size(self) -> int:
        """Number of components of the field, the coefficients of each
        degree of freedom."""
        return self._cpp_object.block_size

    @property
    def num_dofs(self) -> int:
        """Number of degrees of freedom, one per function the space keeps,
        each with a coefficient per component of the field."""
        return self._cpp_object.num_dofs

    @property
    def functions(self) -> npt.NDArray[np.int64]:
        """Basis function of each degree of freedom, its index in the basis
        of the space, with the first direction running fastest."""
        return np.asarray(self._cpp_object.functions, dtype=np.int64)

    @property
    def control_points(self) -> npt.NDArray[np.float64]:
        """Control point of the function of each degree of freedom, of
        shape `(num_dofs, 2)` on a planar patch and `(num_dofs, 3)`
        otherwise, those of the hierarchical functions on a refined patch.

        Raises:
            ValueError: If the space has other degrees or knots than its
                patch, whose control points belong to the basis of the
                patch.
        """
        if not self._spans_patch_basis():
            raise ValueError('a space of other degrees or knots than its '
                             'patch has no control points')

        return self._patch.control_points[self._cpp_object.functions]

    @property
    def boundary_dofs(self) -> npt.NDArray[np.int64]:
        """Degrees of freedom of the functions that do not vanish on the
        boundary of the patch, in increasing order: those of the sides
        normal to any direction, as `side_dofs` gives them."""
        return np.unique(np.concatenate([
            self.side_dofs(direction)
            for direction in range(len(self._degrees))]))

    def side_dofs(self, direction: int) -> npt.NDArray[np.int64]:
        """Degrees of freedom of the functions that do not vanish on the
        two sides of the patch normal to a direction.

        With open knot vectors, as those of `create_rectangle` and
        `create_box`, they are the functions first or last along the
        direction, on each level of a refined patch, the only ones that can
        be non-zero there. The normal component of a divergence-conforming
        velocity is held on them.

        Args:
            direction: The direction normal to the sides.

        Returns:
            The degrees of freedom, in increasing order.

        Raises:
            ValueError: If the direction is not one of the patch.
        """
        if not 0 <= direction < len(self._degrees):
            raise ValueError('the direction must be one of the patch')

        functions = self._cpp_object.functions

        if isinstance(self._basis, _cpp.THBSpline2d):
            on_sides = np.isin(functions,
                               self._basis.boundary_functions(direction))
        else:
            # Index of the function of each degree of freedom along the
            # direction, the first running fastest
            counts = [len(knots) - degree - 1
                      for degree, knots in zip(self._degrees, self._knots)]
            index = np.unravel_index(functions, counts, order='F')[direction]
            on_sides = (index == 0) | (index == counts[direction] - 1)

        return np.flatnonzero(on_sides)

    def _greville_points(self) -> npt.NDArray[np.float64]:
        """Greville point of the function of each degree of freedom, of
        shape `(num_dofs, 2)` in the parameter box, on a patch that is not
        refined."""
        abscissae = [np.array([knots[i + 1:i + degree + 1].mean()
                               for i in range(len(knots) - degree - 1)])
                     for degree, knots in zip(self._degrees, self._knots)]
        nodes = np.meshgrid(*abscissae, indexing='ij')
        points = np.column_stack([node.ravel(order='F') for node in nodes])

        return points[self._cpp_object.functions]

    def _spans_patch_basis(self) -> bool:
        """Whether the basis of the space is that of its patch, of the
        same degrees and knots."""
        return (self._degrees == tuple(self._patch.degrees)
                and all(np.array_equal(own, knots) for own, knots
                        in zip(self._knots, self._patch.knots)))

    def _holds_unknowns(self, num_unknowns: int) -> bool:
        """Whether the space gives each of a number of unknowns a component
        of its field."""
        return self.block_size == num_unknowns

    def _shape(self) -> tuple[int, ...]:
        """Shape of the coefficients of the space, a value per degree of
        freedom and component."""
        if self.block_size == 1:
            return (self.num_dofs,)

        return (self.num_dofs, self.block_size)

    def _coefficients(
        self,
        entries: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Coefficients of each degree of freedom from the entries of a
        vector of the system of the space."""
        return entries.reshape(self._shape()).copy()

    def _entries(
        self,
        coefficients: npt.ArrayLike,
    ) -> npt.NDArray[np.float64]:
        """Entries of a vector of the system of the space from the
        coefficients of each degree of freedom, checked to give every one."""
        coefficients = np.asarray(coefficients, dtype=np.float64)

        if coefficients.shape != self._shape():
            raise ValueError('the coefficients must give every degree of '
                             'freedom of the space')

        return coefficients.ravel()

    def __repr__(self) -> str:
        details = [f'num_dofs={self.num_dofs}']

        if self._degrees != tuple(self._patch.degrees):
            details.append(f'degrees={self._degrees}')

        if self._continuity is not None:
            details.append(f'continuity={self._continuity}')

        if self.block_size != 1:
            details.append(f'block_size={self.block_size}')

        return 'FunctionSpace(' + ', '.join(details) + ')'


class MixedFunctionSpace:
    """Space of several fields on the elements of one planar patch, each a
    function space of its own degrees and block size, their degrees of
    freedom one field after another."""

    _cpp_object: _cpp.MixedFunctionSpace2d | _cpp.THBMixedFunctionSpace2d

    def __init__(self, fields: Sequence[FunctionSpace],
                 piola: bool = False) -> None:
        """Initialize the space of several fields.

        Each field takes a contiguous range of the degrees of freedom, from
        its offset, in the order of the fields.

        The space of a fluid may map its velocity by the Piola transform,
        u∘F = J û / det J, rather than component by component: the fields
        are then the two components of the velocity in parameter space and
        the pressure, mapped as p∘F = p̂ / det J. Both fields of the velocity
        make up each of its components, and the divergence of the velocity,
        (∂₁û₁ + ∂₂û₂) / det J, stays in the pressure space of a
        divergence-conforming space on any map, such as that of a disk,
        where the component-wise velocity loses it. On an affine map both
        give the same velocities.

        Args:
            fields: The spaces of the fields, in the order of their degrees
                of freedom, on one planar patch.
            piola: Whether the Piola transform maps the velocity, the
                fields then a component each of the velocity followed by the
                pressure.

        Raises:
            TypeError: If a field is not a function space, or if the fields
                do not lie on a planar patch.
            ValueError: If there is no field, if the fields do not lie on
                one patch, or if a Piola space does not have three fields of
                one component.
        """
        fields = tuple(fields)

        if not fields:
            raise ValueError('a mixed space needs at least one field')

        if not all(isinstance(field, FunctionSpace) for field in fields):
            raise TypeError('the fields must be function spaces')

        patch = fields[0].patch

        if any(field.patch is not patch for field in fields):
            raise ValueError('the fields must lie on one patch')

        # The compiled mixed spaces are planar, as the problems are so far
        if not isinstance(patch, PlanarPatch):
            raise TypeError('the fields must lie on a planar patch')

        self._fields = fields
        self._cpp_object = patch._cpp_class('MixedFunctionSpace2d')(
            [field._cpp_object for field in fields], piola=bool(piola))

    @classmethod
    def divergence_conforming(
        cls,
        patch: PlanarPatch,
        cell_types: Sequence[CellType] | None = None,
        piola: bool = False,
    ) -> MixedFunctionSpace:
        """The divergence-conforming space of a fluid on a planar patch.

        Its fields are the components of the velocity and the pressure, in
        that order. The pressure takes the basis of the patch, of degrees
        (p, q), and each component of the velocity one degree and one order
        of continuity more along its own direction, (p + 1, q) and
        (p, q + 1). The divergence then maps the velocities onto the
        pressures, so that a velocity whose divergence is orthogonal to
        every pressure is divergence-free at every point. On a refined
        patch, the three hierarchical bases select their functions by the
        domains of its grid, which keeps the divergence of every velocity
        in the pressure space, and the boxes the patch is refined by keep
        it onto.

        On a patch whose map is not affine, such as that of a disk, only the
        velocity mapped by Piola stays divergence-free.

        Args:
            patch: The background patch, a planar patch with open knots.
            cell_types: The type of each element of the patch, with the
                first direction running fastest. Without them, every cell
                lies inside and every function gets a degree of freedom.
            piola: Whether the Piola transform maps the velocity, rather
                than each component of it.

        Returns:
            The space of the velocity and the pressure of the Galerkin
            `StokesElement`.

        Raises:
            TypeError: If the patch is not a planar patch.
            ValueError: If there is not one cell type per element, or if
                the knots of the patch are not open.
        """
        if not isinstance(patch, PlanarPatch):
            raise TypeError('the patch must be a planar patch')

        p, q = patch.degrees

        return cls([FunctionSpace(patch, cell_types, degrees=(p + 1, q)),
                    FunctionSpace(patch, cell_types, degrees=(p, q + 1)),
                    FunctionSpace(patch, cell_types)], piola=piola)

    @property
    def fields(self) -> tuple[FunctionSpace, ...]:
        """Spaces of the fields, in the order of their degrees of freedom."""
        return self._fields

    @property
    def patch(self) -> PlanarPatch:
        """The background patch, whose elements carry the fields."""
        return self._fields[0].patch

    @property
    def num_dofs(self) -> int:
        """Number of degrees of freedom of all the fields."""
        return self._cpp_object.num_dofs

    @property
    def piola(self) -> bool:
        """Whether the Piola transform maps the velocity."""
        return self._cpp_object.piola

    @property
    def offsets(self) -> tuple[int, ...]:
        """First degree of freedom of each field."""
        return tuple(self._cpp_object.offset(field)
                     for field in range(len(self._fields)))

    def _holds_unknowns(self, num_unknowns: int) -> bool:
        """Whether the space gives each of a number of unknowns a field of
        one component."""
        return (len(self._fields) == num_unknowns
                and all(field.block_size == 1 for field in self._fields))

    def _coefficients(
        self,
        entries: npt.NDArray[np.float64],
    ) -> tuple[npt.NDArray[np.float64], ...]:
        """Coefficients of each field from the entries of a vector of the
        system of the space."""
        return tuple(
            field._coefficients(
                entries[offset:offset + math.prod(field._shape())])
            for offset, field in zip(self.offsets, self._fields))

    def _entries(
        self,
        coefficients: Sequence[npt.ArrayLike],
    ) -> npt.NDArray[np.float64]:
        """Entries of a vector of the system of the space from the
        coefficients of each field, checked to give every one."""
        coefficients = list(coefficients)

        if len(coefficients) != len(self._fields):
            raise ValueError('the coefficients must give every degree of '
                             'freedom of the space')

        return np.concatenate([field._entries(each) for field, each
                               in zip(self._fields, coefficients)])

    def __repr__(self) -> str:
        piola = ', piola=True' if self.piola else ''

        return (f'MixedFunctionSpace(num_dofs={self.num_dofs}, '
                f'num_fields={len(self._fields)}{piola})')


def _bspline_basis(
    patch: PlanarPatch | SurfacePatch | VolumePatch,
    degrees: Sequence[int],
    continuity: Sequence[int] | None = None,
) -> tuple[_cpp.BivariateBSpline | _cpp.TrivariateBSpline
           | _cpp.THBSpline2d, tuple[int, ...],
           tuple[npt.NDArray[np.float64], ...]]:
    """B-splines of some degrees on the knots of a patch, with its interior
    knots, or each of them p - s times for a continuity s, and its ends
    repeated once per degree plus one, and their degrees and knots,
    hierarchical on the grid of a refined patch."""
    degrees = tuple(int(degree) for degree in degrees)

    if len(degrees) != len(patch.degrees) or min(degrees) < 0:
        raise ValueError('the degrees must be one non-negative degree per '
                         'direction')

    refined = isinstance(patch, PlanarPatch) and patch.refined

    if continuity is not None:
        continuity = tuple(int(order) for order in continuity)

        # The levels of a refined patch insert their knots once
        if refined:
            raise ValueError('a refined patch keeps the continuity of its '
                             'knots')

        if (len(continuity) != len(degrees)
                or any(not 0 <= order < degree
                       for order, degree in zip(continuity, degrees))):
            raise ValueError('the continuity must be one order per '
                             'direction, from zero to the degree minus one')

    axes = []
    all_knots = []

    for direction, (degree, own, knots) in enumerate(
            zip(degrees, patch.degrees, patch.knots)):
        # Open knots repeat each end once per degree plus one
        start, end = knots[:own + 1], knots[len(knots) - own - 1:]

        if np.any(start != knots[0]) or np.any(end != knots[-1]):
            raise ValueError('the knots of the patch must be open')

        interior = knots[own + 1:len(knots) - own - 1]

        # C^s across a knot of multiplicity p - s
        if continuity is not None:
            interior = np.repeat(np.unique(interior),
                                 degree - continuity[direction])
        knots = np.concatenate([np.full(degree + 1, knots[0]), interior,
                                np.full(degree + 1, knots[-1])])

        axes.append(_cpp.BSpline(degree, knots.tolist()))
        all_knots.append(knots)

    if refined:
        basis = _cpp.THBSpline2d(patch.grid._cpp_object, degrees)
    elif len(axes) == 2:
        basis = _cpp.BivariateBSpline(axes)
    else:
        basis = _cpp.TrivariateBSpline(axes)

    return basis, degrees, tuple(all_knots)
