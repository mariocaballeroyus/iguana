# Copyright (c) 2026 Mario Caballero
# SPDX-License-Identifier: MIT

"""Tests of the stabilizations of a discrete problem"""

import itertools
import math

import numpy as np
import pytest

import iguana
from iguana import (Boundary, CellType, FunctionSpace, GhostPenalty,
                    GradDivPenalty, MixedFunctionSpace, MixedGhostPenalty,
                    NavierStokesElement, NitscheCondition, PoissonElement,
                    QuadratureBoundary, QuadratureDomain,
                    SkeletonNitscheCondition, StokesElement,
                    SurrogateBoundary, VolumeGhostPenalty, classify_cells,
                    cpp, divergence_at_points, flux_at_points,
                    trace_at_points)

try:
    from iguana.petsc import LinearProblem, NonlinearProblem
except ImportError:
    # A build without PETSc skips the tests that solve
    LinearProblem = NonlinearProblem = None

# Centre and radius of a circle off the knot lines of the rectangle three by
# two of fourteen elements along each direction
CENTRE = np.array([1.43, 1.07])
RADIUS = .71

# Gradient of the linear field the shifted problem imposes
GRADIENT = np.array([1., -2.])


def rectangle():
    """Rectangle three by two of quadratic elements, fourteen along each
    direction."""
    return iguana.create_rectangle(lengths=(3., 2.), elements=(14, 14))


def circle(clockwise=False, centre=CENTRE, radius=RADIUS):
    """The circle as four quadratic arcs joined at double knots,
    counterclockwise, or clockwise as an obstacle, whose domain is the
    region around it."""
    corner = np.sqrt(.5)
    points = np.array([[1., 0.], [1., 1.], [0., 1.], [-1., 1.], [-1., 0.],
                       [-1., -1.], [0., -1.], [1., -1.], [1., 0.]])

    # The knots and weights are symmetric, so reversing the points reverses
    # the curve
    if clockwise:
        points = points[::-1]

    return Boundary([iguana.create_curve(
        degree=2, knots=[0., 0., 0., .25, .25, .5, .5, .75, .75, 1., 1., 1.],
        control_points=centre + radius * points,
        weights=[1., corner, 1., corner, 1., corner, 1., corner, 1.])])


def truncated_power(knots, degree, power, start):
    """Coefficients of (t - start)_+^power in the B-splines of a degree on
    knots, by Marsden's identity: for the functions reaching past the start,
    the sum of the products of each choice of power of their inner knots
    minus the start, over the binomial coefficient of the degree and the
    power. The start is the first knot, for (t - start)^power, or a knot
    repeated enough for the spline to lie in the space."""
    coefficients = np.zeros(len(knots) - degree - 1)

    for function in range(len(coefficients)):
        if knots[function + degree + 1] > start:
            inner = knots[function + 1:function + degree + 1] - start
            coefficients[function] = (
                sum(math.prod(chosen) for chosen
                    in itertools.combinations(inner, power))
                / math.comb(degree, power))

    return coefficients


def taylor_hood(patch):
    """The Taylor-Hood space of a linear patch, each component of the
    velocity quadratic and continuous, the pressure the basis of the
    patch."""
    return MixedFunctionSpace(
        [FunctionSpace(patch, degrees=(2, 2), continuity=(0, 0))
         for _ in range(2)] + [FunctionSpace(patch)])


def poisson_operator(element, space, stabilizations):
    """Matrix of a Poisson problem on a space whose cells all lie inside,
    with its boundary imposed by Nitsche's method."""
    patch = space.patch
    cell_types = [CellType.inside] * patch.grid.num_elements

    quadrature = QuadratureDomain(patch)
    quadrature.fill_gauss_legendre(CellType.inside, 3)
    sides = QuadratureBoundary(patch, SurrogateBoundary(patch, cell_types), 3)
    condition = NitscheCondition(element.u, sides, lambda x: np.zeros(len(x)),
                                 40.)
    problem = LinearProblem(element, space, quadrature,
                            np.zeros(quadrature.num_points),
                            conditions=[condition],
                            stabilizations=stabilizations,
                            petsc_options_prefix='continuity_')
    problem.solve()
    size = problem.A.getSize()[0]

    return problem.A.getValues(range(size), range(size))


@pytest.mark.petsc
def test_ghost_penalty_extends_a_shifted_problem():
    """With every function of the patch kept, the inside cells carry the
    shifted boundary method and the ghost penalty extends its solution over
    the rest, so that a linear field is recovered at every degree of
    freedom, those of the cells outside the circle included. So it is with
    two penalties sharing the faces, a weaker one between outside cells,
    with the volume penalty, and with a global penalty on every interior
    face, which vanishes on the linear field between inside cells too."""
    patch = rectangle()
    cell_types = classify_cells(patch, circle()).cell_types
    inside = [CellType.inside if cell == CellType.inside
              else CellType.outside for cell in cell_types]

    quadrature = QuadratureDomain(patch, inside)
    quadrature.fill_gauss_legendre(CellType.inside, 3)
    boundary = QuadratureBoundary(patch, SurrogateBoundary(patch, inside),
                                  3, shift=circle())

    space = FunctionSpace(patch, [CellType.inside] * len(cell_types))
    element = PoissonElement()
    condition = NitscheCondition(element.u, boundary,
                                 lambda x: x @ GRADIENT, 40.)
    ghost = GhostPenalty(element.u, patch, cell_types, .1)
    cut = GhostPenalty(element.u, patch, cell_types, .1, faces='cut')
    void = GhostPenalty(element.u, patch, cell_types, .01, faces='outside')
    every = GhostPenalty(element.u, patch, cell_types, .1, faces='global')

    volume = VolumeGhostPenalty(element.u, patch, cell_types, .1)

    assert cut.num_faces + void.num_faces == ghost.num_faces

    # Fourteen by fourteen elements, thirteen by fourteen interior faces
    # normal to each direction
    assert every.num_faces == 2 * 13 * 14

    for stabilizations in ([ghost], [cut, void], [volume], [every]):
        u = LinearProblem(element, space, quadrature,
                          np.zeros(quadrature.num_points),
                          conditions=[condition],
                          stabilizations=stabilizations,
                          petsc_options_prefix='ghost_').solve()

        # Exact to round-off, which the conditioning of the cells the
        # penalty alone determines amplifies
        assert np.abs(u - space.control_points @ GRADIENT).max() < 1e-9


@pytest.mark.petsc
def test_ghost_penalties_of_a_fluid_take_the_signs_of_its_blocks():
    """For one positive penalty, the ghost penalty of the velocity adds to
    its positive block and that of the pressure to the negative pressure
    block of the symmetric form, so doubling the penalty adds a positive
    block on the velocity and a negative one on the pressure."""
    patch = rectangle()
    cell_types, fractions = classify_cells(patch, circle())
    element = StokesElement(1.5, 3.)

    quadrature = QuadratureDomain(patch, cell_types)

    for cell_type in (CellType.inside, CellType.cut, CellType.outside):
        quadrature.fill_gauss_legendre(cell_type, 3)

    condition = SkeletonNitscheCondition(element.u, patch, cell_types,
                                         circle(),
                                         lambda x: np.zeros((len(x), 2)),
                                         40. * element.viscosity)

    def operator(penalty):
        ghosts = [GhostPenalty(trace, patch, cell_types, penalty)
                  for trace in (element.u, element.p)]
        problem = LinearProblem(element, FunctionSpace(patch, block_size=3),
                                quadrature,
                                np.zeros((quadrature.num_points, 2)),
                                cell_weights=fractions, conditions=[condition],
                                stabilizations=ghosts,
                                pressure_reference=CENTRE,
                                petsc_options_prefix='signs_')
        problem.solve()

        return problem.A

    # Everything but the penalties cancels, the pinned pressure included
    difference = operator(.2)
    difference.axpy(-1., operator(.1))

    rng = np.random.default_rng(0)
    num_dofs = difference.getSize()[0] // 3

    def energy(component):
        coefficients = np.zeros((num_dofs, 3))
        coefficients[:, component] = rng.standard_normal(num_dofs)
        field = difference.createVecRight()
        field.setArray(coefficients.ravel())
        product = difference.createVecLeft()
        difference.mult(field, product)

        return field.dot(product)

    assert energy(0) > 0.
    assert energy(1) > 0.
    assert energy(2) < 0.


@pytest.mark.petsc
def test_normalized_ghost_penalty_is_the_volume_one_on_equal_cells():
    """Normalized, the ghost penalty divides its penalty on each face by
    (p!)^2 (2p + 1), with p the degree of the field across it, so that on
    equal cells of maximal continuity it is the volume ghost penalty of
    half the penalty. On a divergence-conforming velocity, each component
    is a degree higher across the faces normal to it than across the
    others, which the normalization follows face by face."""
    patch = iguana.create_rectangle(lengths=(3., 2.), elements=(6, 4))
    cell_types = [CellType.inside] * patch.grid.num_elements
    element = StokesElement(1.5)
    space = MixedFunctionSpace.divergence_conforming(patch)

    quadrature = QuadratureDomain(patch)
    quadrature.fill_gauss_legendre(CellType.inside, 4)
    sides = QuadratureBoundary(patch, SurrogateBoundary(patch, cell_types), 4)
    condition = NitscheCondition(element.u, sides,
                                 lambda x: np.zeros((len(x), 2)),
                                 40. * element.viscosity)

    def operator(stabilizations):
        problem = LinearProblem(element, space, quadrature,
                                np.zeros((quadrature.num_points, 2)),
                                conditions=[condition],
                                stabilizations=stabilizations,
                                pressure_reference=(1.4, .9),
                                petsc_options_prefix='normalized_')
        problem.solve()
        size = problem.A.getSize()[0]

        return problem.A.getValues(range(size), range(size))

    # On every interior face, the cells all inside the rectangle
    face = GhostPenalty(element.u, patch, cell_types, .3, faces='global',
                        normalized=True)
    volume = VolumeGhostPenalty(element.u, patch, cell_types, .15,
                                faces='global')

    assert face.normalized
    assert repr(face).endswith(', normalized=True)')

    plain = operator([])
    by_face = operator([face]) - plain
    by_volume = operator([volume]) - plain

    assert np.abs(by_face - by_volume).max() < 1e-12 * np.abs(by_face).max()


@pytest.mark.petsc
def test_ghost_penalty_holds_polynomials_of_a_continuous_space():
    """On the quadratic space continuous across every knot, the penalty
    takes the jumps of the first and the second derivatives across each
    face, which vanish on every polynomial of degree two along each
    direction, all of which the space holds."""
    patch = iguana.create_rectangle(lengths=(3., 2.), elements=(6, 4))
    cell_types = [CellType.inside] * patch.grid.num_elements
    space = FunctionSpace(patch, continuity=(0, 0))
    along_x, along_y = space.knots
    element = PoissonElement()
    plain = poisson_operator(element, space, [])

    for normalized in (False, True):
        ghost = GhostPenalty(element.u, patch, cell_types, .3,
                             faces='global', normalized=normalized)
        penalty = poisson_operator(element, space, [ghost]) - plain

        for power_x, power_y in itertools.product(range(3), repeat=2):
            polynomial = np.kron(
                truncated_power(along_y, 2, power_y, 0.),
                truncated_power(along_x, 2, power_x, 0.))

            assert (np.abs(penalty @ polynomial).max()
                    < 1e-12 * np.abs(penalty).max())


@pytest.mark.petsc
def test_normalized_ghost_penalty_takes_each_order_as_the_volume_one():
    """On the quadratic space continuous across every knot, a field whose
    first derivatives alone jump, (x - x0)_+ + (y - y0)_+ with x0 and y0
    knots, or whose second derivatives alone jump, with squares, costs the
    normalized ghost penalty on equal cells what it costs the volume one of
    half the penalty, as any field of maximal continuity does."""
    patch = iguana.create_rectangle(lengths=(3., 2.), elements=(6, 4))
    cell_types = [CellType.inside] * patch.grid.num_elements
    space = FunctionSpace(patch, continuity=(0, 0))
    along_x, along_y = space.knots
    element = PoissonElement()

    face = GhostPenalty(element.u, patch, cell_types, .3, faces='global',
                        normalized=True)
    volume = VolumeGhostPenalty(element.u, patch, cell_types, .15,
                                faces='global')

    plain = poisson_operator(element, space, [])
    by_face = poisson_operator(element, space, [face]) - plain
    by_volume = poisson_operator(element, space, [volume]) - plain

    # The double knots in the middle of each direction
    x0 = np.unique(along_x)[3]
    y0 = np.unique(along_y)[2]

    for power in (1, 2):
        field = (np.kron(np.ones(len(along_y) - 3),
                         truncated_power(along_x, 2, power, x0))
                 + np.kron(truncated_power(along_y, 2, power, y0),
                           np.ones(len(along_x) - 3)))
        energy = field @ by_face @ field

        assert energy > 0.
        assert energy == pytest.approx(field @ by_volume @ field, rel=1e-12)


@pytest.mark.petsc
def test_ghost_penalty_bounds_the_conditioning_of_taylor_hood():
    """On the Taylor-Hood space of a linear patch, each component of the
    velocity quadratic and continuous, the pressure the linear basis of the
    patch, inside a circle that cuts a cell ever less, the ghost penalties
    of the velocity and the pressure keep the condition number of the
    system bounded, and the rigid rotation the circle imposes exact.
    Without them, on the space of the cells that are not outside, the
    condition number grows as the cut shrinks."""
    patch = iguana.create_rectangle(lengths=(3., 2.), elements=(12, 8),
                                    degrees=(1, 1))
    element = StokesElement(1.)
    radius = .7

    def solve(gap, ghost):
        # The circle reaches past the knot line x = 2 by the gap alone
        centre = np.array([2. - radius + gap, 1.11])
        boundary = circle(centre=centre, radius=radius)
        cell_types, fractions = classify_cells(patch, boundary)

        quadrature = QuadratureDomain(patch, cell_types)

        for cell_type in (CellType.inside, CellType.cut, CellType.outside):
            quadrature.fill_gauss_legendre(cell_type, 3)

        def rotation(points):
            return np.column_stack([centre[1] - points[:, 1],
                                    points[:, 0] - centre[0]])

        condition = NitscheCondition(element.u,
                                     QuadratureBoundary(patch, boundary, 4),
                                     rotation, 40.)

        # The penalties extend the fields over every function of the
        # patch, which the space keeps, while without them the functions of
        # outside cells alone are dropped
        kept = None if ghost else cell_types
        space = MixedFunctionSpace(
            [FunctionSpace(patch, kept, degrees=(2, 2), continuity=(0, 0))
             for _ in range(2)] + [FunctionSpace(patch, kept)])
        ghosts = ([GhostPenalty(trace, patch, cell_types, .1)
                   for trace in (element.u, element.p)] if ghost else [])

        problem = LinearProblem(element, space, quadrature,
                                np.zeros((quadrature.num_points, 2)),
                                cell_weights=fractions,
                                conditions=[condition], stabilizations=ghosts,
                                pressure_reference=centre,
                                petsc_options_prefix='taylor_hood_')
        solution = problem.solve()
        size = problem.A.getSize()[0]

        angles = np.linspace(0., 2. * np.pi, 8, endpoint=False)
        points = centre + .5 * radius * np.column_stack([np.cos(angles),
                                                         np.sin(angles)])
        error = np.abs(trace_at_points(element.u, space, solution, points)
                       - rotation(points)).max()

        return np.linalg.cond(problem.A.getValues(range(size),
                                                  range(size))), error

    # The cut fraction of the cells past x = 2 falls from about 1e-3 to
    # about 1e-8
    stabilized = [solve(gap, True) for gap in (1e-3, 1e-6)]
    unstabilized = [solve(gap, False) for gap in (1e-3, 1e-6)]

    # About 7e5 either way, which a penalty of the second derivatives alone
    # leaves singular, blind to the kinks of the functions beyond the circle
    assert all(error < 1e-10 for _, error in stabilized)
    assert all(condition < 1e7 for condition, _ in stabilized)
    assert stabilized[1][0] < 2. * stabilized[0][0]
    assert unstabilized[1][0] > 1e3 * unstabilized[0][0]


@pytest.mark.petsc
@pytest.mark.parametrize('piola', [False, True],
                         ids=['component_wise', 'piola'])
def test_mixed_ghost_penalty_keeps_the_velocity_divergence_free(piola):
    """Around the circle, an obstacle in a channel, on the
    divergence-conforming space that keeps every function, the mixed ghost
    penalty extends the pressure while the continuity equations keep the
    velocity divergence-free in every cell, those inside the obstacle
    included, which a ghost penalty on the pressure breaks. Nitsche's
    method imposes the velocity without the pressure on its test side, and
    the free outflow fixes the pressure, so no pressure is pinned. So it
    does with the velocity mapped by Piola on the channel turned off the
    axes, whose divergence the penalty pairs on any affine map."""
    # The channel turned about the origin, for the velocity mapped by Piola
    angle = .4 if piola else 0.
    turn = np.array([[np.cos(angle), -np.sin(angle)],
                     [np.sin(angle), np.cos(angle)]])
    straight = rectangle()
    patch = iguana.PlanarPatch(cpp.PlanarPatch(
        basis=straight._cpp_object.basis,
        coefficients=straight.control_points @ turn.T))
    centre = turn @ CENTRE
    obstacle = circle(clockwise=True, centre=centre)
    cell_types, fractions = classify_cells(patch, obstacle)
    space = MixedFunctionSpace.divergence_conforming(patch, piola=piola)
    element = StokesElement(1.)

    quadrature = QuadratureDomain(patch, cell_types)

    for cell_type in (CellType.inside, CellType.cut, CellType.outside):
        quadrature.fill_gauss_legendre(cell_type, 4)

    # Poiseuille's flow in through the left side, which vanishes on the
    # walls below and above, the right side left free
    walls = Boundary([iguana.create_curve(
        degree=1, knots=[0., 0., 1., 1.],
        control_points=np.array(ends) @ turn.T)
        for ends in ([(0., 0.), (3., 0.)], [(3., 2.), (0., 2.)],
                     [(0., 2.), (0., 0.)])])

    def inflow(points):
        y = (points @ turn)[:, 1]
        return np.column_stack([y * (2. - y), np.zeros(len(y))]) @ turn.T

    conditions = [
        NitscheCondition(element.u, QuadratureBoundary(patch, walls, 4),
                         inflow, 40., test_pressure=False),
        SkeletonNitscheCondition(element.u, patch, cell_types, obstacle,
                                 lambda x: np.zeros((len(x), 2)), 40.,
                                 test_pressure=False)]

    # Three points across each cell along each direction, off the knot
    # lines, turned with the channel
    offsets = (np.arange(14)[:, None] + [.2, .5, .8]).ravel() / 14.
    grid = np.column_stack([coordinates.ravel() for coordinates in
                            np.meshgrid(3. * offsets, 2. * offsets)])
    points = grid @ turn.T

    def divergence(pressure_ghost):
        ghosts = [GhostPenalty(element.u, patch, cell_types, .1),
                  pressure_ghost]
        solution = LinearProblem(element, space, quadrature,
                                 np.zeros((quadrature.num_points, 2)),
                                 cell_weights=fractions,
                                 conditions=conditions,
                                 stabilizations=ghosts,
                                 petsc_options_prefix='mixed_ghost_').solve()

        # The stress 2μ ε(u) − p I has the trace 2μ div u − 2p in the plane
        trace = sum(flux_at_points(element.u, space, solution, points,
                                   np.tile(normal, (len(points), 1)))[:, axis]
                    for axis, normal in enumerate(np.eye(2)))
        pressure = trace_at_points(element.p, space, solution, points)

        return (trace + 2. * pressure) / (2. * element.viscosity)

    mixed = divergence(MixedGhostPenalty(element, patch, cell_types, .1))
    pressure = divergence(GhostPenalty(element.p, patch, cell_types, .1))
    inside = np.linalg.norm(points - centre, axis=1) < RADIUS

    assert np.abs(mixed).max() < 1e-9
    assert np.abs(pressure[inside]).max() > 1.


@pytest.mark.petsc
@pytest.mark.parametrize('shape', ['rectangle', 'disk'])
def test_grad_div_penalty_is_the_squared_divergence_over_every_cell(shape):
    """The grad-div penalty adds β (div u, div v), so that its matrix K, the
    difference of the tangents of two problems with and without it, gives
    cᵀ K c = β Σ_q w_q (div u_h)² for any coefficients c, with the physical
    divergence and weights at three Gauss points per direction on the
    Taylor-Hood space of a linear patch, on an affine map and on that of a
    disk. It acts on every cell alike, so that the volume fractions of a
    circle in the patch leave it as it is."""
    if shape == 'rectangle':
        patch = iguana.create_rectangle(lengths=(3., 2.), elements=(6, 4),
                                        degrees=(1, 1))
        boundary = circle()
    else:
        patch = iguana.create_disk(1.5, (8, 8), degrees=(1, 1),
                                   center=(.3, -.2))
        boundary = circle(centre=np.array([.4, -.1]), radius=.6)

    _, fractions = classify_cells(patch, boundary)
    space = taylor_hood(patch)
    element = StokesElement(1.)
    penalty = 2.5
    quadrature = QuadratureDomain(patch)
    quadrature.fill_gauss_legendre(CellType.inside, 3)

    def tangent(stabilizations, cell_weights=None):
        problem = NonlinearProblem(element, space, quadrature,
                                   np.zeros((quadrature.num_points, 2)),
                                   cell_weights=cell_weights,
                                   stabilizations=stabilizations,
                                   petsc_options_prefix='grad_div_')
        zero = problem.b.duplicate()
        zero.zeroEntries()
        problem.solver.computeJacobian(zero, problem.A)
        size = problem.A.getSize()[0]

        return problem.A.getValues(range(size), range(size))

    grad_div = [GradDivPenalty(element.u, patch, penalty)]
    matrix = tangent(grad_div) - tangent([])
    weighted = tangent(grad_div, fractions) - tangent([], fractions)

    coefficients = np.random.default_rng(0).standard_normal(len(matrix))
    divergence = divergence_at_points(
        element.u, space, np.split(coefficients, space.offsets[1:]),
        quadrature.positions)
    expected = penalty * quadrature.weights @ divergence ** 2

    assert (abs(coefficients @ matrix @ coefficients - expected)
            < 1e-12 * expected)
    assert np.abs(weighted - matrix).max() < 1e-12 * np.abs(matrix).max()


@pytest.mark.petsc
def test_grad_div_penalty_shrinks_the_divergence_of_taylor_hood():
    """On the Taylor-Hood space of the disk, its walls held, the body force
    (y², 0) drives a flow that the continuity equation leaves divergent, as
    the divergence of its velocity does not lie in the pressure space. The
    L2 norm of the divergence shrinks as the grad-div penalty grows, by
    almost an order of magnitude at 10⁴."""
    patch = iguana.create_disk(1., (8, 8), degrees=(1, 1))
    space = taylor_hood(patch)
    element = StokesElement(1.)
    quadrature = QuadratureDomain(patch)
    quadrature.fill_gauss_legendre(CellType.inside, 3)

    def body_force(points):
        return np.column_stack([points[:, 1] ** 2, np.zeros(len(points))])

    norms = []

    for penalty in (0., 1., 100., 1e4):
        stabilizations = ([GradDivPenalty(element.u, patch, penalty)]
                          if penalty else [])
        solution = LinearProblem(element, space, quadrature, body_force,
                                 stabilizations=stabilizations, walls=True,
                                 pressure_reference=(0., 0.),
                                 petsc_options_prefix='grad_div_').solve()
        divergence = divergence_at_points(element.u, space, solution,
                                          quadrature.positions)
        norms.append(np.sqrt(quadrature.weights @ divergence ** 2))

    # About 7e-4 without the penalty and 9e-5 at 10⁴
    assert all(later < earlier for earlier, later in zip(norms, norms[1:]))
    assert norms[-1] < .2 * norms[0]


@pytest.mark.petsc
def test_navier_stokes_step_with_grad_div_takes_its_own_derivative():
    """A time step of a Navier-Stokes flow on the Taylor-Hood space of the
    disk, stabilized by grad-div, has as its tangent the derivative of its
    residual, which central differences give to rounding, as the residual
    is quadratic in the coefficients."""
    patch = iguana.create_disk(1., (4, 4), degrees=(1, 1))
    element = NavierStokesElement(.01, streamline_upwind=False)
    quadrature = QuadratureDomain(patch)
    quadrature.fill_gauss_legendre(CellType.inside, 3)
    problem = NonlinearProblem(
        element, taylor_hood(patch), quadrature,
        np.zeros((quadrature.num_points, 2)),
        stabilizations=[GradDivPenalty(element.u, patch, 1.)], step=.1,
        petsc_options_prefix='grad_div_step_')

    def residual(coefficients):
        point = problem.b.duplicate()
        point.setArray(coefficients)
        value = problem.b.duplicate()
        problem.solver.computeFunction(point, value)

        return value.getArray().copy()

    rng = np.random.default_rng(1)
    coefficients = rng.standard_normal(problem.b.getSize())
    direction = rng.standard_normal(problem.b.getSize())

    point = problem.b.duplicate()
    point.setArray(coefficients)
    problem.solver.computeJacobian(point, problem.A)
    size = problem.A.getSize()[0]
    derivative = problem.A.getValues(range(size), range(size)) @ direction

    step = 1e-6
    difference = (residual(coefficients + step * direction)
                  - residual(coefficients - step * direction)) / (2. * step)

    assert (np.abs(difference - derivative).max()
            < 1e-7 * np.abs(derivative).max())


@pytest.mark.petsc
def test_invalid_ghost_penalties():
    patch = rectangle()
    cell_types = classify_cells(patch, circle()).cell_types
    element = PoissonElement()

    with pytest.raises(TypeError):
        GhostPenalty('u', patch, cell_types, 1.)

    with pytest.raises(TypeError):
        GhostPenalty(element.u, patch.isocurves()[0], cell_types, 1.)

    with pytest.raises(ValueError):
        GhostPenalty(element.u, patch, cell_types[:-1], 1.)

    with pytest.raises(ValueError):
        GhostPenalty(element.u, patch, cell_types, 0.)

    with pytest.raises(ValueError):
        GhostPenalty(element.u, patch, cell_types, 1., faces='void')

    # The volume penalty checks its arguments as the face one does
    with pytest.raises(TypeError):
        VolumeGhostPenalty('u', patch, cell_types, 1.)

    with pytest.raises(ValueError):
        VolumeGhostPenalty(element.u, patch, cell_types, 0.)

    # The mixed penalty pairs the velocity and the pressure of a fluid
    fluid = StokesElement(1.)

    with pytest.raises(TypeError):
        MixedGhostPenalty(element, patch, cell_types, 1.)

    with pytest.raises(ValueError):
        MixedGhostPenalty(fluid, patch, cell_types, 0.)

    # The grad-div penalty takes the velocity of a fluid
    with pytest.raises(TypeError):
        GradDivPenalty(fluid.p, patch, 1.)

    with pytest.raises(ValueError):
        GradDivPenalty(fluid.u, patch, 0.)

    quadrature = QuadratureDomain(patch)
    quadrature.fill_gauss_legendre(CellType.inside, 3)
    source = np.zeros(quadrature.num_points)

    with pytest.raises(TypeError):
        LinearProblem(element, FunctionSpace(patch), quadrature, source,
                      stabilizations=['ghost'],
                      petsc_options_prefix='invalid_')

    # The pressure of a fluid, foreign to the Poisson element
    pressure = GhostPenalty(StokesElement(1., 3.).p, patch, cell_types, 1.)

    with pytest.raises(ValueError):
        LinearProblem(element, FunctionSpace(patch), quadrature, source,
                      stabilizations=[pressure],
                      petsc_options_prefix='invalid_')

    # The mixed penalty, foreign to the Poisson element
    mixed = MixedGhostPenalty(fluid, patch, cell_types, 1.)

    with pytest.raises(ValueError):
        LinearProblem(element, FunctionSpace(patch), quadrature, source,
                      stabilizations=[mixed], petsc_options_prefix='invalid_')

    # The grad-div penalty, foreign to the Poisson element
    grad_div = GradDivPenalty(fluid.u, patch, 1.)

    with pytest.raises(ValueError):
        LinearProblem(element, FunctionSpace(patch), quadrature, source,
                      stabilizations=[grad_div],
                      petsc_options_prefix='invalid_')

    # The cells must lie on the patch of the space
    other = GhostPenalty(element.u, rectangle(), cell_types, 1.)

    with pytest.raises(ValueError):
        LinearProblem(element, FunctionSpace(patch), quadrature, source,
                      stabilizations=[other], petsc_options_prefix='invalid_')

    # The map of the patch must be affine or in closed form, which the
    # assembly of the stabilizations checks as the problem is built
    bent = patch.control_points.copy()
    bent[20, 1] += .1
    curved = iguana.PlanarPatch(cpp.PlanarPatch(
        basis=patch._cpp_object.basis, coefficients=bent))
    curved_quadrature = QuadratureDomain(curved)
    curved_quadrature.fill_gauss_legendre(CellType.inside, 3)
    ghost = GhostPenalty(element.u, curved, cell_types, 1.)

    with pytest.raises(ValueError):
        LinearProblem(element, FunctionSpace(curved), curved_quadrature,
                      np.zeros(curved_quadrature.num_points),
                      stabilizations=[ghost], petsc_options_prefix='invalid_')
