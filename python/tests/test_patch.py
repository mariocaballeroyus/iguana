# Copyright (c) 2026 Mario Caballero
# SPDX-License-Identifier: MIT

"""Tests of the patches and the isoparametric patches read from them"""

import numpy as np
import pytest

import iguana

LENGTHS = (1., 2., 3.)


def test_invalid_arguments():
    """The factory rejects an argument that is not one per direction."""
    with pytest.raises(ValueError):
        iguana.create_box(lengths=(1., 1.), elements=(1, 1, 1))

    with pytest.raises(ValueError):
        iguana.create_box(lengths=(1., 1., 1.), elements=(1, 1))

    with pytest.raises(ValueError):
        iguana.create_rectangle(lengths=(1., 1., 1.), elements=(1, 1))


def test_control_net():
    """The patch of a block carries its basis and a net spanning it, of unit
    weights."""
    patch = iguana.create_box(lengths=LENGTHS, elements=(3, 2, 2),
                              degrees=(2, 3, 1))
    points = patch.control_points

    assert patch.degrees == (2, 3, 1)
    assert np.array_equal(patch.weights, np.ones(len(points)))

    # A direction of degree p and n elements carries p + n functions,
    # and p + 1 more knots than functions
    assert [len(knot) for knot in patch.knots] == [8, 9, 5]
    assert points.shape == (5 * 5 * 3, 3)
    assert np.allclose(points.min(axis=0), 0.)
    assert np.allclose(points.max(axis=0), LENGTHS)


# Quadratic and cubic, so that a knot plane inside the block weighs
# several layers of the control net rather than a single one
ELEMENTS = (2, 3, 4)
DEGREES = (2, 3, 2)


def knot_planes():
    """Pinned direction and knot line of each isosurface, in order."""
    return [(direction, line)
            for direction in range(3)
            for line in range(ELEMENTS[direction] + 1)]


def station(direction, line):
    """Position of a knot line of the block along its direction."""
    return LENGTHS[direction] * line / ELEMENTS[direction]


def test_boundary_isosurfaces():
    """The first and last isosurface of each direction are the outer
    layers of the control net, in the same numbering."""
    patch = iguana.create_box(lengths=LENGTHS, elements=ELEMENTS,
                              degrees=DEGREES)
    surfaces = patch.isosurfaces()

    # The net numbers the first direction fastest, so it reshapes to
    # (third, second, first) counts
    counts = [degree + span for degree, span in zip(DEGREES, ELEMENTS)]
    net = patch.control_points.reshape(counts[2], counts[1], counts[0], 3)

    layers = {(0, 0): net[:, :, 0], (0, ELEMENTS[0]): net[:, :, -1],
              (1, 0): net[:, 0, :], (1, ELEMENTS[1]): net[:, -1, :],
              (2, 0): net[0, :, :], (2, ELEMENTS[2]): net[-1, :, :]}

    for plane, surface in zip(knot_planes(), surfaces):
        if plane in layers:
            assert np.array_equal(surface.control_points,
                                  layers[plane].reshape(-1, 3))


def test_isosurfaces():
    """Each isosurface lies on its knot plane and carries the basis of
    the two directions it keeps."""
    patch = iguana.create_box(lengths=LENGTHS, elements=ELEMENTS,
                              degrees=DEGREES)
    surfaces = patch.isosurfaces()

    assert len(surfaces) == len(knot_planes())

    for (direction, line), surface in zip(knot_planes(), surfaces):
        kept = [axis for axis in range(3) if axis != direction]
        points = surface.control_points

        # The map is affine, so even a plane inside the block is exact
        assert np.allclose(points[:, direction], station(direction, line))

        assert surface.degrees == tuple(DEGREES[axis] for axis in kept)

        for own, axis in enumerate(kept):
            assert np.allclose(surface.knots[own], patch.knots[axis])

        # It spans the block along the directions it keeps
        assert np.allclose(points[:, kept].min(axis=0), 0.)
        assert np.allclose(points[:, kept].max(axis=0),
                           [LENGTHS[axis] for axis in kept])


def test_surface_isocurves():
    """The isocurves of a surface run along all of its knot lines."""
    patch = iguana.create_box(lengths=LENGTHS, elements=ELEMENTS,
                              degrees=DEGREES)

    for (direction, line), surface in zip(knot_planes(),
                                          patch.isosurfaces()):
        kept = [axis for axis in range(3) if axis != direction]
        curves = surface.isocurves()

        # Pinned in each direction the surface keeps, at every line
        pins = [(axis, curve_line)
                for axis in kept
                for curve_line in range(ELEMENTS[axis] + 1)]

        assert len(curves) == len(pins)

        for (axis, curve_line), curve in zip(pins, curves):
            running = kept[1] if axis == kept[0] else kept[0]
            points = curve.control_points

            assert np.allclose(points[:, direction],
                               station(direction, line))
            assert np.allclose(points[:, axis], station(axis, curve_line))

            assert curve.degree == DEGREES[running]
            assert np.allclose(curve.knots, patch.knots[running])
            assert np.isclose(points[:, running].min(), 0.)
            assert np.isclose(points[:, running].max(), LENGTHS[running])


def test_rectangle_isocurves():
    """The patch of a rectangle keeps its net in the plane, and its
    isocurves run in the plane along all of its knot lines."""
    lengths, elements, degrees = LENGTHS[:2], ELEMENTS[:2], DEGREES[:2]
    patch = iguana.create_rectangle(lengths=lengths, elements=elements,
                                    degrees=degrees)
    points = patch.control_points

    assert isinstance(patch, iguana.PlanarPatch)
    assert points.shape == ((2 + 2) * (3 + 3), 2)
    assert np.allclose(points.min(axis=0), 0.)
    assert np.allclose(points.max(axis=0), lengths)

    pins = [(axis, line) for axis in range(2)
            for line in range(elements[axis] + 1)]
    curves = patch.isocurves()

    assert len(curves) == len(pins)

    for (axis, line), curve in zip(pins, curves):
        running = 1 - axis
        points = curve.control_points

        assert points.shape[1] == 2
        assert np.allclose(points[:, axis], station(axis, line))
        assert curve.degree == degrees[running]
        assert np.isclose(points[:, running].max(), lengths[running])


# A curved net over non-uniform knots, so that neither an affine map nor
# evenly spaced knot lines can hide a misnumbered control point
SURFACE_DEGREES = (2, 3)
SURFACE_KNOTS = ([0., 0., 0., .3, 1., 1., 1.],
                 [-1., -1., -1., -1., .5, 2., 2., 2., 2.])


def surface_net():
    """Control points of a curved surface, the first direction fastest."""
    counts = [len(knot) - degree - 1
              for degree, knot in zip(SURFACE_DEGREES, SURFACE_KNOTS)]
    first, second = np.meshgrid(np.arange(counts[0]), np.arange(counts[1]),
                                indexing='xy')

    return np.column_stack([first.ravel(), second.ravel(),
                            np.sin(first.ravel() + 2. * second.ravel())])


def test_surface_invalid_arguments():
    """The factory rejects directions, knots and nets that do not fit."""
    with pytest.raises(ValueError):
        iguana.create_surface(degrees=(2, 3, 1), knots=SURFACE_KNOTS,
                              control_points=surface_net())

    with pytest.raises(ValueError):
        iguana.create_surface(degrees=SURFACE_DEGREES, knots=SURFACE_KNOTS,
                              control_points=surface_net()[:-1])

    with pytest.raises(ValueError):
        iguana.create_surface(degrees=SURFACE_DEGREES,
                              knots=(SURFACE_KNOTS[0][::-1],
                                     SURFACE_KNOTS[1]),
                              control_points=surface_net())


def test_surface_control_net():
    """The patch of a surface keeps its basis and its net, whose outer
    rows and columns are its boundary isocurves."""
    net = surface_net()
    patch = iguana.create_surface(degrees=SURFACE_DEGREES,
                                  knots=SURFACE_KNOTS, control_points=net)

    assert patch.degrees == SURFACE_DEGREES

    for knots, given in zip(patch.knots, SURFACE_KNOTS):
        assert np.array_equal(knots, given)

    assert np.array_equal(patch.control_points, net)

    # The net numbers the first direction fastest, so it reshapes to
    # (second, first) counts
    counts = [len(knot) - degree - 1
              for degree, knot in zip(SURFACE_DEGREES, SURFACE_KNOTS)]
    grid = net.reshape(counts[1], counts[0], 3)
    curves = patch.isocurves()

    # Two elements in the first direction, two in the second
    boundary = {0: grid[:, 0], 2: grid[:, -1], 3: grid[0], 5: grid[-1]}

    assert len(curves) == 6

    for index, points in boundary.items():
        assert np.array_equal(curves[index].control_points, points)


def test_surface_from_isosurface():
    """An isosurface of a block, rebuilt from its basis and net, has the
    same isocurves."""
    block = iguana.create_box(lengths=LENGTHS, elements=ELEMENTS,
                              degrees=DEGREES)

    for surface in block.isosurfaces():
        rebuilt = iguana.create_surface(degrees=surface.degrees,
                                        knots=surface.knots,
                                        control_points=surface.control_points)

        for curve, copy in zip(surface.isocurves(), rebuilt.isocurves()):
            assert copy.degree == curve.degree
            assert np.array_equal(copy.knots, curve.knots)
            assert np.allclose(copy.control_points, curve.control_points)


def test_curves():
    """A curve lies in the plane or in space, as its control points do, and
    weights make it rational."""
    knots = [0., 0., 0., .5, 1., 1., 1.]
    planar = np.array([[0., 0.], [1., 2.], [2., 0.], [3., 1.]])
    spatial = np.column_stack([planar, [0., 1., 2., 3.]])
    weights = np.array([1., .5, 2., 1.])

    plain = iguana.create_curve(degree=2, knots=knots, control_points=planar)
    rational = iguana.create_curve(degree=2, knots=knots,
                                   control_points=spatial, weights=weights)

    assert plain.degree == rational.degree == 2
    assert np.array_equal(plain.knots, knots)
    assert np.array_equal(plain.control_points, planar)
    assert np.array_equal(rational.control_points, spatial)
    assert np.array_equal(plain.weights, np.ones(4))
    assert np.array_equal(rational.weights, weights)


def test_curve_invalid_arguments():
    """The factory rejects points that lie neither in the plane nor in
    space, and weights that are not positive."""
    knots = [0., 0., 0., 1., 1., 1.]

    with pytest.raises(ValueError):
        iguana.create_curve(degree=2, knots=knots,
                            control_points=np.zeros((3, 4)))

    with pytest.raises(ValueError):
        iguana.create_curve(degree=2, knots=knots,
                            control_points=np.zeros((3, 2)),
                            weights=[1., 0., 1.])


def test_nurbs_isocurve():
    """An isocurve of a NURBS surface blends the rows of the net around its
    knot line by their weights."""
    knots = ([0., 0., 0., 1., 1., 1.], [0., 0., 0., .5, 1., 1., 1.])
    function = np.arange(12)
    net = np.column_stack([function % 3, function // 3, np.sin(function)])
    weights = 1. + .5 * np.cos(function)

    surface = iguana.create_surface(degrees=(2, 2), knots=knots,
                                    control_points=net, weights=weights)

    # The curves pinned in the first direction come first, at its two knot
    # lines, then those pinned in the second, the middle one at v = 1/2
    curve = surface.isocurves()[3]

    # There the two middle rows of the second direction weigh 1/2 each
    rows = net.reshape(4, 3, 3)
    row_weights = weights.reshape(4, 3)
    total = row_weights[1] + row_weights[2]
    blend = (row_weights[1, :, None] * rows[1]
             + row_weights[2, :, None] * rows[2]) / total[:, None]

    assert np.allclose(curve.weights, .5 * total)
    assert np.allclose(curve.control_points, blend)


def test_refined_patch_is_the_same_map():
    """A patch refined around an element is the same map on truncated
    hierarchical B-splines: the marked element gives way to the box of
    degree + 2 elements holding it, cut short at the far sides, and the
    patch keeps its degrees, its knots and its affine map."""
    patch = iguana.create_rectangle(lengths=(2., 3.), elements=(7, 6))

    assert not patch.refined
    assert patch.grid.num_elements == 42

    # The box of 4 by 4 elements from the corner, then the box of 4 by 4
    # fine elements from the corner, the first fine element being numbered
    # after the 26 coarse ones left
    refined = patch.refine([10], boxes=True)
    corner = refined.refine([26], boxes=True)

    assert refined.refined
    assert refined.degrees == patch.degrees
    assert all(np.array_equal(fine, coarse)
               for fine, coarse in zip(refined.knots, patch.knots))
    assert np.array_equal(np.bincount(refined.grid.levels), [26, 64])
    assert np.array_equal(np.bincount(corner.grid.levels), [26, 48, 64])

    # The refined map inverts as the affine map it still is
    assert np.allclose(refined.invert_points([[1., 1.5], [2., 3.]]),
                       [[.5, .5], [1., 1.]])

    # The hierarchical functions have a control point each
    assert len(corner.control_points) > len(patch.control_points)
    assert patch.grid == iguana.HierarchicalGrid(patch.degrees, patch.knots)

    with pytest.raises(TypeError):
        refined.isocurves()

    # Without boxes the element alone is refined, its four children
    # numbered after the 41 other coarse elements
    plain = patch.refine([10])

    assert np.array_equal(np.bincount(plain.grid.levels), [41, 4])
    assert np.allclose(plain.grid.bounds[41:, 0].min(axis=0),
                       [3. / 7., 1. / 6.])

    with pytest.raises(ValueError):
        patch.refine([42])


def test_disk():
    """The disk maps the parameter square onto the disk in closed form: its
    quadrature measures the area of the disk and places its points inside
    it, the inverse sends the centre to the middle of the square, the
    images of its corners to them and a point outside the disk outside the
    square, and it has no control points, isocurves or refinement."""
    radius, center = 1.5, np.array([.3, -.2])
    disk = iguana.create_disk(radius, elements=(8, 8), center=center)

    quadrature = iguana.QuadratureDomain(disk)
    quadrature.fill_gauss_legendre(iguana.CellType.inside, 8)

    assert quadrature.weights.sum() == pytest.approx(np.pi * radius ** 2,
                                                     rel=1e-12)
    assert np.linalg.norm(quadrature.positions - center, axis=1).max() < radius

    corner = center + radius * np.sqrt(.5)
    parameters = disk.invert_points([center, corner,
                                     center + [2. * radius, 0.]])

    assert np.allclose(parameters[:2], [[.5, .5], [1., 1.]], atol=1e-12)
    assert parameters[2, 0] > 1.

    # Mapping the parameters of the points brings them back
    points = quadrature.positions
    assert np.allclose(disk.map_points(disk.invert_points(points)), points,
                       rtol=0., atol=1e-12)

    with pytest.raises(ValueError):
        disk.map_points([[1.5, .5]])

    assert disk.closed_form
    assert repr(disk).endswith('closed_form=True)')

    with pytest.raises(ValueError):
        disk.control_points

    with pytest.raises(TypeError):
        disk.isocurves()

    with pytest.raises(ValueError):
        disk.refine([0])

    for invalid in ({'radius': 0., 'elements': (4, 4)},
                    {'radius': 1., 'elements': (4, 4), 'center': (0.,)}):
        with pytest.raises(ValueError):
            iguana.create_disk(**invalid)
