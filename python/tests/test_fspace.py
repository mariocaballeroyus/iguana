# Copyright (c) 2026 Mario Caballero
# SPDX-License-Identifier: MIT

"""Tests of the function spaces of a patch"""

import numpy as np
import pytest

import iguana
from iguana import CellType, FunctionSpace, MixedFunctionSpace


def rectangle():
    """Rectangle of three linear elements along x and one along y."""
    return iguana.create_rectangle(lengths=(3., 1.), elements=(3, 1),
                                   degrees=(1, 1))


def test_outside_functions():
    patch = rectangle()
    space = FunctionSpace(patch, [CellType.inside, CellType.cut,
                                  CellType.outside])

    # The functions at x = 3 live on the outside cell alone, while those at
    # x = 2 reach the cut cell and keep their unknowns
    kept = patch.control_points[:, 0] < 3.

    assert space.num_dofs == 6
    assert np.array_equal(space.control_points, patch.control_points[kept])


def test_every_cell_inside():
    patch = iguana.create_box(lengths=(1., 2., 3.), elements=(2, 1, 2),
                              degrees=(2, 1, 1))
    space = FunctionSpace(patch)

    assert space.patch is patch
    assert space.num_dofs == len(patch.control_points)
    assert np.array_equal(space.control_points, patch.control_points)


def test_nurbs_surface():
    """A NURBS surface spans its space with its rational functions."""
    net = [[0., 0., 0.], [1., 0., 1.], [0., 1., 1.], [1., 1., 0.]]
    surface = iguana.create_surface(degrees=(1, 1),
                                    knots=([0., 0., 1., 1.],
                                           [0., 0., 1., 1.]),
                                    control_points=net,
                                    weights=[1., 2., 3., 4.])
    space = FunctionSpace(surface)

    assert space.num_dofs == 4
    assert np.array_equal(space.control_points, surface.control_points)


def test_block_size():
    """A field of several components gives each degree of freedom a
    coefficient per component, the degrees of freedom staying those of the
    functions."""
    patch = rectangle()
    space = FunctionSpace(patch, block_size=3)

    assert space.block_size == 3
    assert space.num_dofs == FunctionSpace(patch).num_dofs


def test_other_degrees():
    """A space of other degrees spans the B-splines of those degrees on the
    knots of its patch, its interior knots kept and its ends repeated once
    per degree plus one, and drops those supported on outside cells alone,
    as the space of the patch does."""
    patch = rectangle()
    space = FunctionSpace(patch, [CellType.inside, CellType.cut,
                                  CellType.outside], degrees=(2, 2))

    assert space.degrees == (2, 2)

    for knots, linear in zip(space.knots, patch.knots):
        assert np.array_equal(knots, np.concatenate([[0.] * 3, linear[2:-2],
                                                     [1.] * 3]))

    # Five quadratic functions along x, the last on the outside cell alone,
    # by three along y, the first direction running fastest
    kept = [along_x + 5 * along_y for along_y in range(3)
            for along_x in range(4)]

    assert space.num_dofs == 12
    assert np.array_equal(space.functions, kept)

    # The first function along x and those first or last along y reach the
    # boundary, the last along x being dropped
    assert np.array_equal(space.boundary_dofs, [0, 1, 2, 3, 4, 8, 9, 10, 11])

    with pytest.raises(ValueError):
        space.control_points

    # The degrees of the patch give its own space
    same = FunctionSpace(patch, degrees=(1, 1))

    assert np.array_equal(same.control_points, patch.control_points)


def test_reduced_continuity():
    """With a continuity s, every interior knot repeats p - s times, so the
    quadratic C^0 space of a Taylor-Hood velocity has two functions per
    element along each direction on the cells of the patch, and drops
    those supported on outside cells alone. It shares a mixed space with
    the pressure of the patch, and the maximal continuity gives the space
    of the patch."""
    patch = rectangle()
    cell_types = [CellType.inside, CellType.cut, CellType.outside]
    space = FunctionSpace(patch, cell_types, degrees=(2, 2),
                          continuity=(0, 0))

    for knots, linear in zip(space.knots, patch.knots):
        assert np.array_equal(knots, np.concatenate([
            [0.] * 3, np.repeat(linear[2:-2], 2), [1.] * 3]))

    # Seven functions along x, the last two on the outside cell alone, by
    # three along y, the first direction running fastest
    kept = [along_x + 7 * along_y for along_y in range(3)
            for along_x in range(5)]

    assert space.num_dofs == 15
    assert np.array_equal(space.functions, kept)
    assert repr(space).endswith('continuity=(0, 0))')

    with pytest.raises(ValueError):
        space.control_points

    pressure = FunctionSpace(patch, cell_types)
    mixed = MixedFunctionSpace([space, space, pressure])

    assert mixed.offsets == (0, 15, 30)
    assert mixed.num_dofs == 30 + pressure.num_dofs

    same = FunctionSpace(patch, continuity=(0, 0))

    assert np.array_equal(same.control_points, patch.control_points)


def test_divergence_conforming_space():
    """Each component of the velocity takes one degree more along its own
    direction than the pressure, which takes the basis of the patch, the
    fields numbered one after another."""
    patch = iguana.create_rectangle(lengths=(2., 3.), elements=(3, 2))
    space = MixedFunctionSpace.divergence_conforming(patch)

    assert space.patch is patch
    assert all(field.patch is patch for field in space.fields)
    assert [field.degrees for field in space.fields] == [(3, 2), (2, 3),
                                                        (2, 2)]

    # Six by four, five by five and five by four functions
    assert space.offsets == (0, 24, 49)
    assert space.num_dofs == 69

    # The same fields, their velocity mapped by Piola
    piola = MixedFunctionSpace.divergence_conforming(patch, piola=True)

    assert piola.piola and not space.piola
    assert piola.num_dofs == space.num_dofs
    assert repr(piola).endswith('piola=True)')


def test_invalid_arguments():
    with pytest.raises(TypeError):
        FunctionSpace('patch')

    with pytest.raises(ValueError):
        FunctionSpace(rectangle(), [CellType.inside])

    with pytest.raises(ValueError):
        FunctionSpace(rectangle(), block_size=0)

    # A degree per direction, non-negative, on open knots of B-splines
    for degrees in ((2,), (-1, 1)):
        with pytest.raises(ValueError):
            FunctionSpace(rectangle(), degrees=degrees)

    unclamped = iguana.create_surface(degrees=(1, 1),
                                      knots=([0., .5, 1., 1.5],
                                             [0., 0., 1., 1.]),
                                      control_points=np.eye(4, 3))

    with pytest.raises(ValueError):
        FunctionSpace(unclamped, degrees=(2, 1))

    rational = iguana.create_surface(degrees=(1, 1),
                                     knots=([0., 0., 1., 1.],
                                            [0., 0., 1., 1.]),
                                     control_points=np.eye(4, 3),
                                     weights=[1., 2., 3., 4.])

    with pytest.raises(TypeError):
        FunctionSpace(rational, degrees=(2, 2))

    with pytest.raises(TypeError):
        FunctionSpace(rational, continuity=(0, 0))

    # An order per direction, from zero to the degree minus one, on a patch
    # that is not refined
    for continuity in ((0,), (-1, 0), (1, 0)):
        with pytest.raises(ValueError):
            FunctionSpace(rectangle(), continuity=continuity)

    refined = iguana.create_rectangle(lengths=(1., 1.),
                                      elements=(4, 4)).refine([0])

    with pytest.raises(ValueError):
        FunctionSpace(refined, continuity=(1, 1))

    # The fields of a mixed space, function spaces on one planar patch
    with pytest.raises(ValueError):
        MixedFunctionSpace([])

    with pytest.raises(TypeError):
        MixedFunctionSpace(['field'])

    with pytest.raises(ValueError):
        MixedFunctionSpace([FunctionSpace(rectangle()),
                            FunctionSpace(rectangle())])

    box = iguana.create_box(lengths=(1., 1., 1.), elements=(1, 1, 1))

    with pytest.raises(TypeError):
        MixedFunctionSpace([FunctionSpace(box)])

    with pytest.raises(TypeError):
        MixedFunctionSpace.divergence_conforming(box)

    # Piola maps a field of one component per direction, then the pressure
    with pytest.raises(ValueError):
        MixedFunctionSpace([FunctionSpace(rectangle()) for _ in range(2)],
                           piola=True)


def test_refined_divergence_conforming_space():
    """On a refined patch each field spans the truncated hierarchical
    B-splines of its degrees on the grid of the patch, the pressure those
    of the patch itself, and the sides of the patch hold the functions
    first or last along their normal on every level."""
    patch = iguana.create_rectangle(lengths=(2., 3.), elements=(7, 6))
    refined = patch.refine([10], boxes=True)
    space = MixedFunctionSpace.divergence_conforming(refined)
    first, second, pressure = space.fields

    assert space.patch is refined
    assert [field.degrees for field in space.fields] == [(3, 2), (2, 3),
                                                        (2, 2)]
    assert pressure.num_dofs == len(refined.control_points)
    assert np.array_equal(pressure.control_points, refined.control_points)
    assert space.offsets == (0, first.num_dofs,
                             first.num_dofs + second.num_dofs)

    # The hierarchical basis of the velocity along x holds every function
    # of the coarse one, 10 by 8 of degrees (3, 2), but the 4 by 4 whose
    # supports lie in the 4 by 4 elements of the refined box, and the 8 by
    # 8 functions of the fine level whose supports lie in it
    assert first.num_dofs == 10 * 8 - 4 * 4 + 8 * 8
    assert len(first.functions) == first.num_dofs

    # Along the side x = 0, the 4 coarse functions left first along x and
    # the 8 fine ones; along x = 2, the 8 coarse functions last along x
    assert len(first.side_dofs(0)) == 4 + 8 + 8
    assert np.array_equal(
        first.boundary_dofs,
        np.unique(np.concatenate([first.side_dofs(0), first.side_dofs(1)])))

    with pytest.raises(ValueError):
        first.side_dofs(2)

    with pytest.raises(ValueError):
        first.control_points
