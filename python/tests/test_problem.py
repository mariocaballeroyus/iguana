# Copyright (c) 2026 Mario Caballero
# SPDX-License-Identifier: MIT

"""Tests of the linear and nonlinear problems on a function space, solved
with PETSc"""

import itertools
import math
import re
import weakref

import numpy as np
import pytest

import iguana
from iguana import (Boundary, CellType, Derivatives, ElasticityElement,
                    FunctionSpace, GhostPenalty, GradDivPenalty,
                    HierarchicalGrid, LagrangeMultiplierCondition,
                    MixedFunctionSpace, MixedGhostPenalty,
                    NavierStokesElement, NeumannCondition, NitscheCondition,
                    PenaltyCondition, PoissonElement, QuadratureBoundary,
                    QuadratureDomain, SkeletonMultiplierCondition,
                    SkeletonNitscheCondition, StokesElement,
                    SurrogateBoundary, classify_cells, divergence_at_points,
                    flux_at_points, trace_at_points)

try:
    from petsc4py import PETSc

    from iguana.petsc import LinearProblem, NonlinearProblem
except ImportError:
    # A build without PETSc skips every test, which all solve
    PETSc = LinearProblem = NonlinearProblem = None

pytestmark = pytest.mark.petsc


def rectangle():
    """Rectangle of sides 2 and 3 with quadratic elements, three along x and
    two along y."""
    return iguana.create_rectangle(lengths=(2., 3.), elements=(3, 2))


def gauss_quadrature(patch):
    """Gauss quadrature of a patch whose cells all lie inside, exact for the
    products of quadratic functions through an affine map."""
    quadrature = QuadratureDomain(patch)
    quadrature.fill_gauss_legendre(CellType.inside, 3)

    return quadrature


def edges(patch):
    """Quadrature of the boundary of a patch, the surrogate boundary of its
    cells, all inside."""
    num_cells = HierarchicalGrid(patch.degrees, patch.knots).num_elements
    surrogate = SurrogateBoundary(patch, [CellType.inside] * num_cells)

    return QuadratureBoundary(patch, surrogate, 3)


def sides(patch):
    """Quadrature of the boundary of a rectangle from the origin, a curve
    per side, counterclockwise from the bottom one."""
    width, height = patch.control_points.max(axis=0)
    corners = [(0., 0.), (width, 0.), (width, height), (0., height)]

    return QuadratureBoundary(patch, Boundary([iguana.create_curve(
        degree=1, knots=[0., 0., 1., 1.],
        control_points=[corners[side], corners[(side + 1) % 4]])
        for side in range(4)]), 3)


def coefficients(knots):
    """Coefficients of t (1 - t) in a quadratic B-spline basis, the polar
    form (t_{i+1} + t_{i+2}) / 2 - t_{i+1} t_{i+2}."""
    first, second = knots[1:-2], knots[2:-1]

    return (first + second) / 2. - first * second


def quadratic_flow(patch):
    """Coefficients of the flow u = (x^2, −2 x y), which has no divergence,
    and of the pressure p = x + y on a rectangle of quadratic elements from
    the origin, of shape `(num_dofs, 3)`. In parameters, x is the width
    times t, whose coefficients are the means of the inner knots of each
    function, and those of t^2 their products; those of x + y are its values
    at the control points. With every cell inside, each function keeps its
    own index, the first direction running fastest."""
    width, height = patch.control_points.max(axis=0)
    t, s = ((knots[1:-2] + knots[2:-1]) / 2. for knots in patch.knots)
    t_squared = patch.knots[0][1:-2] * patch.knots[0][2:-1]

    return np.column_stack([np.kron(np.ones(len(s)), width ** 2 * t_squared),
                            -2. * np.kron(height * s, width * t),
                            patch.control_points.sum(axis=1)])


def blossoms(knots, degree, power):
    """Coefficients of t^k in a B-spline basis of a degree, the blossom of
    each function: the mean of the products of k of its inner knots."""
    count = len(knots) - degree - 1

    return np.array([np.mean([np.prod(chosen) for chosen in
                              itertools.combinations(
                                  knots[i + 1:i + degree + 1], power)])
                     for i in range(count)])


def parallelogram():
    """Parallelogram inside the rectangle of sides 2 and 3, of straight
    sides counterclockwise, with no side along the cells."""
    corner, first, second = np.array([[.5, .7], [.9, .25], [.15, 1.5]])
    corners = [corner, corner + first, corner + first + second,
               corner + second]

    return Boundary([iguana.create_curve(
        degree=1, knots=[0., 0., 1., 1.],
        control_points=[corners[side], corners[(side + 1) % 4]])
        for side in range(4)])


def square(scale=1.):
    """Square of side 1 inside the rectangle of sides 2 and 3, of straight
    sides counterclockwise, both scaled by a factor."""
    lower, upper = scale * np.array([.5, 1.25]), scale * np.array([1.5, 2.25])
    corners = np.array([lower, [upper[0], lower[1]], upper,
                        [lower[0], upper[1]]])

    return Boundary([iguana.create_curve(
        degree=1, knots=[0., 0., 1., 1.],
        control_points=[corners[side], corners[(side + 1) % 4]])
        for side in range(4)])


def polynomial(terms):
    """The polynomial sum c x^i y^j of terms (c, i, j), as a function of
    points."""
    return lambda points: sum(c * points[:, 0] ** i * points[:, 1] ** j
                              for c, i, j in terms)


def polynomial_derivatives(*components):
    """Exact derivatives d_x^a d_y^b of the polynomial sum c x^i y^j of terms
    (c, i, j), as a condition shifted with the equation takes them, or of
    those of each component of a body force, given their terms."""
    def derivatives(points, order):
        x, y = points.T
        each = [np.column_stack([
            sum(c * math.perm(i, a) * math.perm(j, b)
                * x ** max(i - a, 0) * y ** max(j - b, 0)
                for c, i, j in terms) * np.ones(len(points))
            for b in range(order + 1) for a in range(order + 1 - b)])
            for terms in components]

        return each[0] if len(each) == 1 else np.stack(each, axis=2)

    return Derivatives(derivatives)


def cubic_coefficients(space, terms):
    """Coefficients of the polynomial sum c x^i y^j of terms (c, i, j) in a
    cubic space of a rectangle from the origin, by the blossoms of each
    power along each side."""
    width, height = space.patch.control_points.max(axis=0)
    knots_x, knots_y = space.knots

    return sum(c * np.kron(height ** j * blossoms(knots_y, 3, j),
                           width ** i * blossoms(knots_x, 3, i))
               for c, i, j in terms)


def stokes():
    """Element of a fluid, its velocity the quadratic flow, and the body
    force that drives it, f = −div(2μ ε(u)) + ∇p = (1 − 2μ, 1)."""
    element = StokesElement(1.5, 3.)

    def velocity(points):
        x, y = points.T
        return np.column_stack([x * x, -2. * x * y])

    def body_force(points):
        return np.tile([1. - 2. * element.viscosity, 1.], (len(points), 1))

    return element, velocity, body_force


def poisson_problem():
    """Arguments and keywords of the Poisson problem of b . x, imposed by
    Nitsche's method."""
    patch = rectangle()
    element = PoissonElement()
    quadrature = gauss_quadrature(patch)
    b = np.array([1., -2.])
    condition = NitscheCondition(element.u, edges(patch), lambda x: x @ b,
                                 40.)

    return ((element, FunctionSpace(patch), quadrature,
             np.zeros(quadrature.num_points)),
            {'conditions': [condition]})


def stokes_problem():
    """Arguments and keywords of the Stokes problem of the quadratic flow,
    imposed by Nitsche's method, its pressure fixed by a reference."""
    patch = rectangle()
    element, velocity, body_force = stokes()
    condition = NitscheCondition(element.u, edges(patch), velocity,
                                 40. * element.viscosity)

    return ((element, FunctionSpace(patch, block_size=3),
             gauss_quadrature(patch), body_force),
            {'conditions': [condition], 'pressure_reference': (1., 1.6)})


def shifted_stokes_problem():
    """Arguments and keywords of the Stokes problem of the quadratic flow
    inside a square, by the generalized shifted boundary method, its
    pressure fixed by a reference."""
    patch = iguana.create_rectangle(lengths=(2., 3.), elements=(6, 6))
    boundary = square()
    cell_types, fractions = classify_cells(patch, boundary)
    element, velocity, body_force = stokes()

    quadrature = QuadratureDomain(patch, cell_types)

    for cell_type in (CellType.inside, CellType.cut, CellType.outside):
        quadrature.fill_gauss_legendre(cell_type, 3)

    condition = SkeletonNitscheCondition(element.u, patch, cell_types,
                                         boundary, velocity,
                                         40. * element.viscosity)
    ghosts = [GhostPenalty(trace, patch, cell_types, .1)
              for trace in (element.u, element.p)]

    return ((element, FunctionSpace(patch, block_size=3), quadrature,
             body_force),
            {'cell_weights': fractions, 'conditions': [condition],
             'stabilizations': ghosts, 'pressure_reference': (1., 1.75)})


def test_quadratic_solution_is_exact():
    # More elements along x than along y, so that the order of the degrees
    # of freedom matters, and sides that set positions apart from parameters
    width, height = 2., 3.
    patch = iguana.create_rectangle(lengths=(width, height), elements=(4, 3))
    space = FunctionSpace(patch)
    element = PoissonElement()

    def source(points):
        x, y = points.T
        return 2. * (x * (width - x) + y * (height - y))

    # The quadratic splines hold u = x (width - x) y (height - y), which
    # vanishes on the boundary, so Nitsche's method, consistent, finds it
    # exactly
    condition = NitscheCondition(element.u, edges(patch),
                                 lambda x: np.zeros(len(x)), 40.)
    problem = LinearProblem(element, space, gauss_quadrature(patch), source,
                            conditions=[condition],
                            petsc_options_prefix='quadratic_')
    u = problem.solve()

    # In parameters, x (width - x) is width^2 t (1 - t). With every cell
    # inside, each function keeps its own index, the first direction
    # running fastest
    along_x = width ** 2 * coefficients(patch.knots[0])
    along_y = height ** 2 * coefficients(patch.knots[1])

    assert np.allclose(u, np.kron(along_y, along_x), rtol=0., atol=1e-12)


def test_stokes_flow_is_exact():
    """The quadratic splines hold the flow and the pressure, so with the
    velocity imposed all around by Nitsche's method the Stokes element
    finds them exactly, the pressure up to the constant its reference
    fixes, zero at the function nearest the reference."""
    patch = rectangle()
    space = FunctionSpace(patch, block_size=3)
    element, velocity, body_force = stokes()

    condition = NitscheCondition(element.u, edges(patch), velocity,
                                 40. * element.viscosity)
    problem = LinearProblem(element, space, gauss_quadrature(patch),
                            body_force, conditions=[condition],
                            pressure_reference=(1., 1.6),
                            petsc_options_prefix='stokes_')
    u = problem.solve()
    exact = quadratic_flow(patch)
    nearest = np.argmin(np.linalg.norm(space.control_points - [1., 1.6],
                                       axis=1))

    assert u.shape == (space.num_dofs, 3)
    assert np.allclose(u[:, :2], exact[:, :2], rtol=0., atol=1e-12)
    assert np.allclose(u[:, 2] - u[nearest, 2], exact[:, 2]
                       - exact[nearest, 2], rtol=0., atol=1e-12)
    assert u[nearest, 2] == 0.


def test_stokes_flow_by_lagrange_multipliers_is_exact():
    """Lagrange multipliers on both components of the velocity impose the
    quadratic flow on every side exactly, the pressure reference fixing the
    constant that the pressure would otherwise trade with them."""
    patch = rectangle()
    space = FunctionSpace(patch, block_size=3)
    element, velocity, body_force = stokes()

    condition = LagrangeMultiplierCondition(element.u, sides(patch), velocity)
    u = LinearProblem(element, space, gauss_quadrature(patch), body_force,
                      conditions=[condition], pressure_reference=(1., 1.6),
                      petsc_options_prefix='stokes_').solve()
    exact = quadratic_flow(patch)
    nearest = np.argmin(np.linalg.norm(space.control_points - [1., 1.6],
                                       axis=1))

    assert np.allclose(u[:, :2], exact[:, :2], rtol=0., atol=1e-12)
    assert np.allclose(u[:, 2] - u[nearest, 2], exact[:, 2]
                       - exact[nearest, 2], rtol=0., atol=1e-12)


@pytest.mark.parametrize('test_pressure, symmetric',
                         [(True, True), (False, True), (False, False)],
                         ids=['default', 'pressure_free', 'skew_pressure_free'])
def test_stokes_flow_on_a_divergence_conforming_space_is_exact(test_pressure,
                                                               symmetric):
    """Each component of the velocity one degree higher along its own
    direction holds the flow, and the pressure the basis of the patch, so
    the Galerkin Stokes element finds them exactly with the velocity imposed
    all around by Nitsche's method, each field in its own array, the
    pressure up to the constant its reference fixes. Leaving the pressure
    out of the test side keeps them, and only then does the imposed velocity
    stay out of the continuity equations."""
    patch = rectangle()
    space = MixedFunctionSpace.divergence_conforming(patch)
    _, velocity, body_force = stokes()
    element = StokesElement(1.5)

    # Four points integrate the products of the cubic functions exactly
    quadrature = QuadratureDomain(patch)
    quadrature.fill_gauss_legendre(CellType.inside, 4)

    condition = NitscheCondition(element.u, edges(patch), velocity,
                                 40. * element.viscosity, symmetric=symmetric,
                                 test_pressure=test_pressure)
    problem = LinearProblem(element, space, quadrature, body_force,
                            conditions=[condition],
                            pressure_reference=(1., 1.6),
                            petsc_options_prefix='divergence_')
    u_x, u_y, p = problem.solve()

    # The load of the continuity equations, which only the adjoint holds
    load = problem.b.getArray()[space.offsets[2]:]

    assert (np.abs(load).max() > 0.) == test_pressure

    # In parameters, x^2 is the width squared times t^2, and x y the
    # product of the sides and of t along each, each by its blossoms
    width, height = patch.control_points.max(axis=0)
    first, second, pressure = space.fields
    count = len(first.knots[1]) - first.degrees[1] - 1
    exact_x = np.kron(np.ones(count),
                      width ** 2 * blossoms(first.knots[0], 3, 2))
    exact_y = -2. * np.kron(height * blossoms(second.knots[1], 3, 1),
                            width * blossoms(second.knots[0], 2, 1))
    exact_p = pressure.control_points.sum(axis=1)
    nearest = np.argmin(np.linalg.norm(pressure.control_points - [1., 1.6],
                                       axis=1))

    assert [field.shape for field in (u_x, u_y, p)] == [(24,), (25,), (20,)]
    assert np.allclose(u_x, exact_x, rtol=0., atol=1e-10)
    assert np.allclose(u_y, exact_y, rtol=0., atol=1e-10)
    assert np.allclose(p - p[nearest], exact_p - exact_p[nearest], rtol=0.,
                       atol=1e-10)
    assert p[nearest] == 0.


def test_pressure_free_test_side_across_faces():
    """Inside a square, on a divergence-conforming space that keeps every
    function, Nitsche's condition on the faces where the weights jump, its
    test side without the pressure, keeps the imposed velocity out of the
    continuity equations and finds the flow."""
    patch = iguana.create_rectangle(lengths=(2., 3.), elements=(6, 6))
    boundary = square()
    cell_types, fractions = classify_cells(patch, boundary)
    space = MixedFunctionSpace.divergence_conforming(patch)
    _, velocity, body_force = stokes()
    element = StokesElement(1.5)

    quadrature = QuadratureDomain(patch, cell_types)

    for cell_type in (CellType.inside, CellType.cut, CellType.outside):
        quadrature.fill_gauss_legendre(cell_type, 4)

    condition = SkeletonNitscheCondition(element.u, patch, cell_types,
                                         boundary, velocity,
                                         40. * element.viscosity,
                                         test_pressure=False)
    ghosts = [GhostPenalty(trace, patch, cell_types, .1)
              for trace in (element.u, element.p)]
    problem = LinearProblem(element, space, quadrature, body_force,
                            cell_weights=fractions, conditions=[condition],
                            stabilizations=ghosts,
                            pressure_reference=(1., 1.75),
                            petsc_options_prefix='divergence_gsbm_')
    u_x, u_y, _ = problem.solve()

    assert np.abs(problem.b.getArray()[space.offsets[2]:]).max() == 0.

    # In parameters, as for the flow on the whole rectangle, to round-off,
    # which the cells the penalties alone determine amplify
    width, height = patch.control_points.max(axis=0)
    first, second, _ = space.fields
    count = len(first.knots[1]) - first.degrees[1] - 1
    exact_x = np.kron(np.ones(count),
                      width ** 2 * blossoms(first.knots[0], 3, 2))
    exact_y = -2. * np.kron(height * blossoms(second.knots[1], 3, 1),
                            width * blossoms(second.knots[0], 2, 1))

    assert np.abs(u_x - exact_x).max() < 1e-8
    assert np.abs(u_y - exact_y).max() < 1e-8


def multipliers_problem(stabilization, scale=1.):
    """Stokes problem of the quadratic flow inside the square, on a
    divergence-conforming space that keeps every function, with skeleton
    multipliers of a stabilization across the faces where the weights jump
    and multipliers on the bottom of the patch, both scaled by a factor."""
    patch = iguana.create_rectangle(lengths=(2. * scale, 3. * scale),
                                    elements=(6, 6))
    boundary = square(scale)
    cell_types, fractions = classify_cells(patch, boundary)
    space = MixedFunctionSpace.divergence_conforming(patch)
    _, velocity, body_force = stokes()
    element = StokesElement(1.5)

    quadrature = QuadratureDomain(patch, cell_types)

    for cell_type in (CellType.inside, CellType.cut, CellType.outside):
        quadrature.fill_gauss_legendre(cell_type, 4)

    condition = SkeletonMultiplierCondition(element.u, patch, cell_types,
                                            boundary, velocity,
                                            40. * element.viscosity,
                                            stabilization=stabilization)

    # On the bottom of the patch, beyond the square, the extension of the
    # flow holds its normal velocity, so that the multipliers of a boundary
    # condition there, numbered before those of the faces, vanish
    bottom = LagrangeMultiplierCondition(
        element.u, QuadratureBoundary(patch, Boundary([iguana.create_curve(
            degree=1, knots=[0., 0., 1., 1.],
            control_points=[(0., 0.), (2. * scale, 0.)])]), 3),
        velocity, normal=True)

    ghosts = [GhostPenalty(trace, patch, cell_types, .1)
              for trace in (element.u, element.p)]
    problem = LinearProblem(element, space, quadrature, body_force,
                            cell_weights=fractions,
                            conditions=[condition, bottom],
                            stabilizations=ghosts,
                            pressure_reference=(scale, 1.75 * scale),
                            petsc_options_prefix='multipliers_gsbm_')

    return problem, condition, bottom


@pytest.mark.parametrize('stabilization', [0., 1e-3, .1, 1., 10.])
def test_stokes_flow_by_skeleton_multipliers(stabilization):
    """Inside a square, on a divergence-conforming space that keeps every
    function, multipliers on its sides impose the normal velocity across the
    faces where the weights jump, and Nitsche's method the tangential one.
    The continuity equations take nothing from the boundary, the flow is
    exact in the square, and the multipliers are the pressure at the closest
    points, with the constant its reference fixes, to the round-off that the
    saddle point amplifies more than Nitsche's method alone. Stabilized, as
    they are that pressure, they stay so."""
    problem, condition, bottom = multipliers_problem(stabilization)
    space = problem._space
    element = condition.trace._element
    _, velocity, _ = stokes()
    assert condition.multipliers is None

    u_x, u_y, p = problem.solve()

    # The load of the continuity equations, before those of the multipliers
    load = problem.b.getArray()[space.offsets[2]:space.num_dofs]

    assert np.abs(load).max() == 0.

    # Points of the square, where the flow is physical
    points = np.array(list(itertools.product(np.linspace(.55, 1.45, 7),
                                             np.linspace(1.3, 2.2, 7))))
    computed = trace_at_points(element.u, space, (u_x, u_y, p), points)

    assert np.abs(computed - velocity(points)).max() < 1e-9

    # The pressure x + y, linear, has its values at the control points as
    # coefficients, up to the constant of the reference
    constant = p[0] - space.fields[2].control_points[0].sum()

    assert np.abs(condition.multipliers - constant
                  - condition.closest_points.sum(axis=1)).max() < 1e-7
    assert np.abs(bottom.multipliers).max() < 1e-7


def test_stabilized_skeleton_multipliers_scale_with_the_cells():
    """The stabilization adds − (γ / μ) |j| (μ_k − c_k, h μ_l) to the matrix
    of the multipliers, off the row that ties them to the pressure: nothing
    without it, a matrix linear in γ with a negative diagonal, and four
    times as large on cells twice as large, whose faces and sizes double."""
    def multiplier_matrix(stabilization, scale=1.):
        """Rows of the skeleton multipliers, the last unknowns, but the last
        one, in their columns."""
        problem, condition, _ = multipliers_problem(stabilization, scale)
        problem.solve()
        count = condition._cpp_conditions[0].num_multipliers
        size = problem.A.getSize()[0]
        rows = np.arange(size - count, size - 1, dtype=PETSc.IntType)
        columns = np.arange(size - count, size, dtype=PETSc.IntType)

        return problem.A.getValues(rows, columns)

    matrix = multiplier_matrix(.5)

    assert np.abs(multiplier_matrix(0.)).max() == 0.
    assert np.all(np.diagonal(matrix) < 0.)
    assert np.allclose(multiplier_matrix(1.), 2. * matrix, rtol=1e-12,
                       atol=0.)
    assert np.allclose(multiplier_matrix(.5, 2.), 4. * matrix, rtol=1e-12,
                       atol=0.)


def test_stokes_flow_by_the_generalized_shifted_boundary_method():
    """Inside a square, with the volume fractions weighting the cells of a
    space that keeps every function, Nitsche's condition on the faces where
    they jump and ghost penalties on the velocity and the pressure find the
    flow and the pressure at every degree of freedom, those beyond the
    square included."""
    patch = iguana.create_rectangle(lengths=(2., 3.), elements=(6, 6))
    boundary = square()
    cell_types, fractions = classify_cells(patch, boundary)
    element, velocity, body_force = stokes()

    quadrature = QuadratureDomain(patch, cell_types)

    for cell_type in (CellType.inside, CellType.cut, CellType.outside):
        quadrature.fill_gauss_legendre(cell_type, 3)

    condition = SkeletonNitscheCondition(element.u, patch, cell_types,
                                         boundary, velocity,
                                         40. * element.viscosity)
    ghosts = [GhostPenalty(trace, patch, cell_types, .1)
              for trace in (element.u, element.p)]
    u = LinearProblem(element, FunctionSpace(patch, block_size=3),
                      quadrature, body_force, cell_weights=fractions,
                      conditions=[condition], stabilizations=ghosts,
                      pressure_reference=(1., 1.75),
                      petsc_options_prefix='stokes_gsbm_').solve()
    exact = quadratic_flow(patch)

    # Exact to round-off, which the conditioning of the cells the penalties
    # alone determine amplifies
    assert np.abs(u[:, :2] - exact[:, :2]).max() < 1e-9
    assert np.abs((u[:, 2] - u[:, 2].mean())
                  - (exact[:, 2] - exact[:, 2].mean())).max() < 1e-9


@pytest.mark.parametrize('kind', ['divergence_conforming', 'stabilized',
                                  'piola'])
def test_navier_stokes_flow_by_the_generalized_shifted_boundary_method(kind):
    """Inside a square, the flow u = (x, −y) with p = −(x² + y²) / 2 solves
    the Navier-Stokes equations without a force, the pressure gradient
    balancing its convection (x, y). Newton's method finds it exactly, by
    multipliers on the faces where the weights jump on a
    divergence-conforming space, or by Nitsche's method there with the
    pressure stabilized on equal orders, with ghost penalties on the
    velocity and the pressure. So does the Galerkin element on the space
    whose velocity Piola maps, shifted and extended alike."""
    patch = iguana.create_rectangle(lengths=(2., 3.), elements=(6, 6))
    boundary = square()
    cell_types, fractions = classify_cells(patch, boundary)
    stabilized = kind == 'stabilized'
    element = NavierStokesElement(1.5, pressure_stabilization=stabilized,
                                  streamline_upwind=kind != 'piola')

    def velocity(points):
        return points * [1., -1.]

    quadrature = QuadratureDomain(patch, cell_types)

    for cell_type in (CellType.inside, CellType.cut, CellType.outside):
        quadrature.fill_gauss_legendre(cell_type, 4)

    penalty = 40. * element.viscosity

    if stabilized:
        space = FunctionSpace(patch, block_size=3)
        condition = SkeletonNitscheCondition(element.u, patch, cell_types,
                                             boundary, velocity, penalty)
    else:
        space = MixedFunctionSpace.divergence_conforming(
            patch, piola=kind == 'piola')
        condition = SkeletonMultiplierCondition(element.u, patch, cell_types,
                                                boundary, velocity, penalty)

    ghosts = [GhostPenalty(trace, patch, cell_types, .1)
              for trace in (element.u, element.p)]
    problem = NonlinearProblem(
        element, space, quadrature, np.zeros((quadrature.num_points, 2)),
        cell_weights=fractions, conditions=[condition],
        stabilizations=ghosts, pressure_reference=(1., 1.75),
        petsc_options_prefix=f'navier_stokes_gsbm_{kind}_')
    solution = problem.solve()

    # Points of the square, where the flow is physical
    points = np.array(list(itertools.product(np.linspace(.55, 1.45, 7),
                                             np.linspace(1.3, 2.2, 7))))
    p = trace_at_points(element.p, space, solution, points)
    exact = -(points ** 2).sum(axis=1) / 2.

    assert problem.solver.getIterationNumber() > 1
    assert np.abs(trace_at_points(element.u, space, solution, points)
                  - velocity(points)).max() < 1e-9
    assert np.abs((p - p[0]) - (exact - exact[0])).max() < 1e-9


def test_stokes_at_high_degree_by_the_generalized_shifted_boundary_method():
    """Inside a parallelogram, with the volume fractions weighting the cells
    of a cubic space that keeps every function, Nitsche's condition on the
    faces where they jump, shifted with the Stokes equation off the corners
    too, and ghost penalties on the velocity and the pressure find a cubic
    flow and a quadratic pressure at every degree of freedom, with the body
    force given by its derivatives or interpolated, and the series from the
    boundary or the surrogate."""
    patch = iguana.create_rectangle(lengths=(2., 3.), elements=(8, 12),
                                    degrees=(3, 3))
    boundary = parallelogram()
    cell_types, fractions = classify_cells(patch, boundary)
    space = FunctionSpace(patch, block_size=3)
    quadrature = QuadratureDomain(patch, cell_types)

    for cell_type in (CellType.inside, CellType.cut, CellType.outside):
        quadrature.fill_gauss_legendre(cell_type, 4)

    # u = (2 x^2 y + x^3 / 3, −2 x y^2 − x^2 y), free of divergence, and
    # p = x^2 − x y + y
    element = StokesElement(1.5, 3.)
    mu = element.viscosity
    flow = [[(2., 2, 1), (1. / 3., 3, 0)], [(-2., 1, 2), (-1., 2, 1)]]
    pressure = [(1., 2, 0), (-1., 1, 1), (1., 0, 1)]

    # f = −μ Δu + ∇p, linear
    force = [[(2. - 2. * mu, 1, 0), (-4. * mu - 1., 0, 1)],
             [(4. * mu - 1., 1, 0), (2. * mu, 0, 1), (1., 0, 0)]]

    def velocity(points):
        return np.column_stack([polynomial(terms)(points) for terms in flow])

    def body_force(points):
        return np.column_stack([polynomial(terms)(points)
                                for terms in force])

    exact = np.column_stack([cubic_coefficients(space, terms)
                             for terms in flow + [pressure]])

    for given, center in itertools.product(
            (polynomial_derivatives(*force), body_force),
            ('boundary', 'surrogate')):
        condition = SkeletonNitscheCondition(
            element.u, patch, cell_types, boundary, velocity,
            40. * element.viscosity, source=given, center=center)
        ghosts = [GhostPenalty(trace, patch, cell_types, .1)
                  for trace in (element.u, element.p)]
        u = LinearProblem(element, space, quadrature, body_force,
                          cell_weights=fractions, conditions=[condition],
                          stabilizations=ghosts, pressure_reference=(1., 1.5),
                          petsc_options_prefix='stokes_shift_').solve()

        # Exact to round-off, which the conditioning of the cells the
        # penalties alone determine amplifies, the pressure up to a constant
        assert (np.abs(u[:, :2] - exact[:, :2]).max()
                < 1e-8 * np.abs(exact[:, :2]).max())
        assert (np.abs((u[:, 2] - u[:, 2].mean())
                       - (exact[:, 2] - exact[:, 2].mean())).max()
                < 1e-8 * np.abs(exact[:, 2]).max())


def test_poisson_at_high_degree_by_the_generalized_shifted_boundary_method():
    """Inside a parallelogram, with the volume fractions weighting the cells
    of a cubic space that keeps every function, Nitsche's condition on the
    faces where they jump, shifted with the equation off the corners too,
    and a ghost penalty find a cubic field at every degree of freedom, those
    beyond the parallelogram included, and the field with a harmonic one
    added once its values change, with the source given by its derivatives
    or interpolated, and the series from the boundary or the surrogate."""
    patch = iguana.create_rectangle(lengths=(2., 3.), elements=(8, 12),
                                    degrees=(3, 3))
    boundary = parallelogram()
    cell_types, fractions = classify_cells(patch, boundary)
    space = FunctionSpace(patch, [CellType.inside] * len(cell_types))

    quadrature = QuadratureDomain(patch, cell_types)

    for cell_type in (CellType.inside, CellType.cut, CellType.outside):
        quadrature.fill_gauss_legendre(cell_type, 4)

    # u = x^3 − 2 x^2 y + x y^2 / 2 + y^3 − x + 2 y + 1, and the harmonic
    # x^3 − 3 x y^2
    cubic = [(1., 3, 0), (-2., 2, 1), (.5, 1, 2), (1., 0, 3), (-1., 1, 0),
             (2., 0, 1), (1., 0, 0)]
    harmonic = [(1., 3, 0), (-3., 1, 2)]

    # f = −Δu = −7 x − 2 y for both
    linear = [(-7., 1, 0), (-2., 0, 1)]

    def source(points):
        x, y = points.T
        return -7. * x - 2. * y

    element = PoissonElement()
    ghost = GhostPenalty(element.u, patch, cell_types, .5)

    for given, center in itertools.product(
            (polynomial_derivatives(linear), source),
            ('boundary', 'surrogate')):
        condition = SkeletonNitscheCondition(
            element.u, patch, cell_types, boundary, polynomial(cubic), 320.,
            source=given, center=center)
        problem = LinearProblem(element, space, quadrature, source,
                                cell_weights=fractions,
                                conditions=[condition],
                                stabilizations=[ghost],
                                petsc_options_prefix='poisson_gsbm_')

        # Exact to round-off, which the conditioning of the cells the
        # penalty alone determines amplifies
        for terms in (cubic, cubic + harmonic):
            condition.values = polynomial(terms)
            exact = cubic_coefficients(space, terms)

            assert (np.abs(problem.solve() - exact).max()
                    < 1e-8 * np.abs(exact).max())


def test_quadratic_displacement_is_exact():
    """The quadratic splines hold u = (x^2, y^2), whose divergence does not
    vanish, so that both Lamé parameters count, and Nitsche's method,
    consistent, finds it at every degree of freedom with the body force
    f = −μ Δu − (λ + μ) ∇ div u."""
    width, height = 2., 3.
    patch = iguana.create_rectangle(lengths=(width, height), elements=(4, 3))
    element = ElasticityElement(10., .3)
    lame, shear = element.lame, element.shear_modulus

    def displacement(points):
        return points ** 2

    condition = NitscheCondition(element.u, edges(patch), displacement,
                                 40. * (lame + 2. * shear))
    u = LinearProblem(element, FunctionSpace(patch, block_size=2),
                      gauss_quadrature(patch),
                      lambda x: np.full((len(x), 2), -2. * shear
                                        - 2. * (lame + shear)),
                      conditions=[condition],
                      petsc_options_prefix='elastic_').solve()

    # In parameters, x^2 is the width squared times the products of the inner
    # knots of each function, the first direction running fastest
    t_squared, s_squared = (knots[1:-2] * knots[2:-1] for knots in patch.knots)
    exact_x = np.kron(np.ones(len(s_squared)), width ** 2 * t_squared)
    exact_y = np.kron(height ** 2 * s_squared, np.ones(len(t_squared)))

    assert u.shape == (exact_x.size, 2)
    assert np.allclose(u, np.column_stack([exact_x, exact_y]), rtol=0.,
                       atol=1e-11)


@pytest.mark.parametrize('plane_stress', [True, False],
                         ids=['plane_stress', 'plane_strain'])
def test_uniaxial_tension_is_exact(plane_stress):
    """A traction s on the right side of a rectangle free on top stretches it
    by s / E and contracts it by ν s / E in plane stress, and by the same
    with E / (1 − ν²) and ν / (1 − ν) in plane strain, a linear field the
    splines hold, its values imposed on the two other sides."""
    young, nu, stress = 10., .3, 2.
    element = ElasticityElement(young, nu, plane_stress=plane_stress)
    stiffness = young if plane_stress else young / (1. - nu ** 2)
    ratio = nu if plane_stress else nu / (1. - nu)
    width, height = 2., 3.
    patch = iguana.create_rectangle(lengths=(width, height), elements=(3, 2))
    space = FunctionSpace(patch, block_size=2)

    def displacement(points):
        return points * [stress / stiffness, -ratio * stress / stiffness]

    def side(start, end):
        return QuadratureBoundary(patch, Boundary([iguana.create_curve(
            degree=1, knots=[0., 0., 1., 1.], control_points=[start, end])]),
            3)

    # Counterclockwise, so that the normals point outwards
    penalty = 40. * (element.lame + 2. * element.shear_modulus)
    conditions = [
        NitscheCondition(element.u, side((0., 0.), (width, 0.)), displacement,
                         penalty),
        NitscheCondition(element.u, side((0., height), (0., 0.)), displacement,
                         penalty),
        NeumannCondition(element.u, side((width, 0.), (width, height)),
                         lambda x: np.tile([stress, 0.], (len(x), 1)))]
    u = LinearProblem(element, space, gauss_quadrature(patch),
                      lambda x: np.zeros((len(x), 2)), conditions=conditions,
                      petsc_options_prefix='tension_').solve()

    assert np.allclose(u, displacement(space.control_points), rtol=0.,
                       atol=1e-11)


def tension(element, stretch, rollers=False):
    """Problem of a rectangle stretched along x, and its displacement, under
    large displacements. The nominal traction P = F_xx S_xx on its left and
    right sides, with S_yy = 0 as its top and bottom are free, makes the
    deformation homogeneous, E_yy = −λ / (λ + 2μ) E_xx, a linear field the
    splines hold. Penalties on its values along the left side and the bottom
    leave out only the rigid motions, as those sides carry no reaction, so that
    they do not disturb it. With `rollers`, normal Lagrange multipliers hold
    those sides instead, and the left one carries the reaction to the pull
    on the right one."""
    lame, shear = element.lame, element.shear_modulus
    strain = (stretch ** 2 - 1.) / 2.
    contraction = lame / (lame + 2. * shear)
    stress = (2. * shear + lame * (1. - contraction)) * strain
    across = math.sqrt(1. - 2. * contraction * strain)

    width, height = 2., 3.
    patch = iguana.create_rectangle(lengths=(width, height), elements=(3, 2))

    def displacement(points):
        return points * [stretch - 1., across - 1.]

    def side(start, end):
        return QuadratureBoundary(patch, Boundary([iguana.create_curve(
            degree=1, knots=[0., 0., 1., 1.], control_points=[start, end])]),
            3)

    pull = NeumannCondition(element.u, side((width, 0.), (width, height)),
                            lambda x: np.tile([stretch * stress, 0.],
                                              (len(x), 1)))

    if rollers:
        conditions = [
            LagrangeMultiplierCondition(element.u, side((0., 0.), (width, 0.)),
                                        displacement, normal=True),
            LagrangeMultiplierCondition(element.u,
                                        side((0., height), (0., 0.)),
                                        displacement, normal=True),
            pull]
    else:
        penalty = 1e3 * (lame + 2. * shear)
        conditions = [
            PenaltyCondition(element.u, side((0., 0.), (width, 0.)),
                             displacement, penalty),
            PenaltyCondition(element.u, side((0., height), (0., 0.)),
                             displacement, penalty),
            pull,
            NeumannCondition(element.u, side((0., height), (0., 0.)),
                             lambda x: np.tile([-stretch * stress, 0.],
                                               (len(x), 1)))]

    arguments = (element, FunctionSpace(patch, block_size=2),
                 gauss_quadrature(patch), lambda x: np.zeros((len(x), 2)))

    return arguments, {'conditions': conditions}, displacement


@pytest.mark.parametrize('plane_stress', [False, True],
                         ids=['plane_strain', 'plane_stress'])
def test_uniaxial_tension_under_large_displacements(plane_stress):
    """Newton's method finds the exact stretch of a large strain, in several
    steps, as the residual of a solid is not affine. Its tolerance is tight, as
    the penalties make the first residual a large one to be relative to."""
    element = ElasticityElement(10., .3, plane_stress=plane_stress)
    arguments, keywords, displacement = tension(element, 1.3)
    problem = NonlinearProblem(*arguments, **keywords,
                               petsc_options_prefix='large_',
                               petsc_options={'snes_rtol': 1e-13,
                                              'ksp_type': 'preonly',
                                              'pc_type': 'lu'})
    u = problem.solve()

    assert problem.solver.getIterationNumber() > 1
    assert np.allclose(u, displacement(arguments[1].control_points), rtol=0.,
                       atol=1e-9)


def test_rollers_by_lagrange_multipliers_under_large_displacements():
    """Normal Lagrange multipliers hold a solid on rollers under large
    displacements, which Nitsche's method cannot, and leave its stretch
    exact. Those of the left side balance the pull on the right one, and
    those of the bottom carry nothing."""
    element = ElasticityElement(10., .3)
    arguments, keywords, displacement = tension(element, 1.3, rollers=True)
    bottom, left, pull = keywords['conditions']

    # Rollers moved by a translation, which the normal components of the
    # values carry
    translation = np.array([.1, -.2])

    for rollers in (bottom, left):
        rollers.values = lambda x: displacement(x) + translation

    u = NonlinearProblem(*arguments, **keywords,
                         petsc_options_prefix='rollers_').solve()

    assert np.allclose(u, displacement(arguments[1].control_points)
                       + translation, rtol=0., atol=1e-12)
    assert np.allclose(left.multipliers, -pull.values[0, 0], rtol=0.,
                       atol=1e-12)
    assert np.allclose(bottom.multipliers, 0., rtol=0., atol=1e-12)


def test_problem_chooses_the_theory_of_a_solid():
    """One element gives the theory of small displacements in a linear problem
    and that of large ones in a nonlinear problem, which agree for a small
    load and differ for a large one."""
    element = ElasticityElement(10., .3)

    for stretch, agree in ((1. + 1e-6, True), (1.3, False)):
        arguments, keywords, _ = tension(element, stretch)
        small = LinearProblem(*arguments, **keywords,
                              petsc_options_prefix='small_').solve()
        large = NonlinearProblem(*arguments, **keywords,
                                 petsc_options_prefix='large_').solve()
        difference = np.abs(small - large).max() / np.abs(large).max()

        assert difference < 1e-5 if agree else difference > 1e-2


def test_invalid_navier_stokes():
    """A Navier-Stokes element needs a positive viscosity and
    stabilization, and a nonlinear problem, as a linear one takes it at
    rest. A condition shifted with the equation refuses it, the shift
    holding the Stokes equation."""
    for arguments in ((0.,), (1., 0.)):
        with pytest.raises(ValueError):
            NavierStokesElement(*arguments)

    patch = rectangle()
    element = NavierStokesElement(1.5)

    with pytest.raises(TypeError, match='nonlinear'):
        LinearProblem(element, FunctionSpace(patch, block_size=3),
                      gauss_quadrature(patch), np.zeros((1, 2)),
                      petsc_options_prefix='invalid_navier_stokes_')

    cell_types, _ = classify_cells(patch, square())

    with pytest.raises(ValueError, match='Navier-Stokes'):
        SkeletonNitscheCondition(element.u, patch, cell_types, square(),
                                 [0., 0.], 40.,
                                 source=lambda x: np.zeros((len(x), 2)))


def test_stokes_flow_inside_the_walls_of_a_disk():
    """The walls of the disk hold the velocity mapped by Piola along every
    side of the square, with the pressure at its corners, where every
    divergence vanishes. The flow u = curl (1 − r²)², which vanishes on the
    circle, with p = xy, is then found to the accuracy of the cells, the
    velocity divergence-free and the pressure too away from the corners,
    near which it grows without bound."""
    patch = iguana.create_disk(1., (8, 8))
    space = MixedFunctionSpace.divergence_conforming(patch, piola=True)
    element = StokesElement(1.)
    quadrature = QuadratureDomain(patch)
    quadrature.fill_gauss_legendre(CellType.inside, 6)

    def velocity(points):
        x, y = points.T
        bubble = 1. - x ** 2 - y ** 2
        return np.column_stack([-4. * y * bubble, 4. * x * bubble])

    # −Δu + ∇p, with −Δu = 32 (−y, x) and ∇p = (y, x)
    def body_force(points):
        x, y = points.T
        return np.column_stack([-31. * y, 33. * x])

    solution = LinearProblem(element, space, quadrature, body_force,
                             walls=True, pressure_reference=(0., 0.),
                             petsc_options_prefix='walls_').solve()

    # Points on three circles inside the disk, away from the corners
    angles = np.linspace(0., 2. * np.pi, 24, endpoint=False)
    points = np.concatenate([
        radius * np.column_stack([np.cos(angles), np.sin(angles)])
        for radius in (.1, .4, .7)])
    p = trace_at_points(element.p, space, solution, points)
    exact = points.prod(axis=1)

    assert np.abs(trace_at_points(element.u, space, solution, points)
                  - velocity(points)).max() < 5e-3
    assert np.abs(divergence_at_points(element.u, space, solution,
                                       points)).max() < 1e-12
    assert np.abs((p - p.mean()) - (exact - exact.mean())).max() < 2e-2


def test_walls_hold_the_velocity_alone_of_a_taylor_hood_space():
    """On the Taylor-Hood space of the disk, whose divergences do not all
    vanish at the corners of the square, the walls hold the velocity alone
    and leave every pressure free, as holding the velocity functions on
    the boundary entry by entry does. The body force (1, 0) of the flow
    u = 0 with p = x takes the same solution either way."""
    patch = iguana.create_disk(1., (8, 8), degrees=(1, 1))
    space = MixedFunctionSpace(
        [FunctionSpace(patch, degrees=(2, 2), continuity=(0, 0))
         for _ in range(2)] + [FunctionSpace(patch)])
    element = StokesElement(1.)
    quadrature = QuadratureDomain(patch)
    quadrature.fill_gauss_legendre(CellType.inside, 3)

    def solve(**holding):
        return LinearProblem(element, space, quadrature,
                             np.tile([1., 0.], (quadrature.num_points, 1)),
                             pressure_reference=(0., 0.),
                             petsc_options_prefix='taylor_hood_walls_',
                             **holding).solve()

    held = np.concatenate([space.offsets[component]
                           + space.fields[component].boundary_dofs
                           for component in (0, 1)])
    by_walls = solve(walls=True)
    by_entries = solve(fixed=(held, np.zeros(len(held))))

    assert all(np.abs(walls - entries).max() < 1e-12
               for walls, entries in zip(by_walls, by_entries))


@pytest.mark.parametrize('taylor_hood', [False, True],
                         ids=['divergence_conforming', 'taylor_hood'])
def test_couette_flow_around_a_cylinder_inside_a_disk(taylor_hood):
    """A cylinder of radius 0.4 turning at unit speed inside the walls of
    the unit disk drives Couette's flow u_θ = A r + B / r between them, by
    the generalized shifted boundary method, with ghost penalties extending
    the velocity and the pressure into the cylinder, where the flow does
    not continue smoothly. With the velocity mapped by Piola, multipliers
    across the faces where the volume fractions jump impose it, the mixed
    ghost penalty extends the pressure, and the velocity stays
    divergence-free. On the Taylor-Hood space, the skew-symmetric Nitsche
    condition imposes it across those faces and a grad-div penalty
    controls the divergence. Both follow the flow to the accuracy of the
    cells."""
    patch = iguana.create_disk(1., (16, 16),
                               degrees=(1, 1) if taylor_hood else (2, 2))
    radius = .4
    corner = np.sqrt(.5)
    points = np.array([[1., 0.], [1., 1.], [0., 1.], [-1., 1.], [-1., 0.],
                       [-1., -1.], [0., -1.], [1., -1.], [1., 0.]])

    # Clockwise, as an obstacle whose domain is the region around it
    cylinder = Boundary([iguana.create_curve(
        degree=2, knots=[0., 0., 0., .25, .25, .5, .5, .75, .75, 1., 1., 1.],
        control_points=radius * points[::-1],
        weights=[1., corner, 1., corner, 1., corner, 1., corner, 1.])])
    cell_types, fractions = classify_cells(patch, cylinder)
    element = StokesElement(1.)

    quadrature = QuadratureDomain(patch, cell_types)

    for cell_type in (CellType.inside, CellType.cut, CellType.outside):
        quadrature.fill_gauss_legendre(cell_type, 4)

    def turning(points):
        return np.column_stack([-points[:, 1], points[:, 0]])

    if taylor_hood:
        space = MixedFunctionSpace(
            [FunctionSpace(patch, degrees=(2, 2), continuity=(0, 0))
             for _ in range(2)] + [FunctionSpace(patch)])
        condition = SkeletonNitscheCondition(element.u, patch, cell_types,
                                             cylinder, turning, 0., order=2,
                                             symmetric=False)
        stabilizations = [
            GhostPenalty(element.u, patch, cell_types, 1., normalized=True),
            GhostPenalty(element.p, patch, cell_types, .3, normalized=True),
            GradDivPenalty(element.u, patch, 100. * element.viscosity)]
    else:
        space = MixedFunctionSpace.divergence_conforming(patch, piola=True)
        condition = SkeletonMultiplierCondition(element.u, patch, cell_types,
                                                cylinder, turning, 40.)
        stabilizations = [GhostPenalty(element.u, patch, cell_types, .1,
                                       normalized=True),
                          MixedGhostPenalty(element, patch, cell_types, .1)]

    solution = LinearProblem(
        element, space, quadrature, np.zeros((quadrature.num_points, 2)),
        cell_weights=fractions, conditions=[condition],
        stabilizations=stabilizations, walls=True,
        pressure_reference=(.7, 0.), petsc_options_prefix='couette_').solve()

    # Points on circles between the cylinder and the wall
    angles = np.linspace(0., 2. * np.pi, 48, endpoint=False)
    points = np.concatenate([
        r * np.column_stack([np.cos(angles), np.sin(angles)])
        for r in (.45, .6, .75, .9)])
    r = np.linalg.norm(points, axis=1, keepdims=True)
    a = -radius ** 2 / (1. - radius ** 2)
    b = radius ** 2 / (1. - radius ** 2)

    error = np.abs(trace_at_points(element.u, space, solution, points)
                   - (a + b / r ** 2) * turning(points)).max()

    # About 1e-2 by Piola and 3e-2 on Taylor-Hood
    if taylor_hood:
        assert error < 3.5e-2
    else:
        assert error < 2e-2
        assert np.abs(divergence_at_points(element.u, space, solution,
                                           points)).max() < 1e-10


def test_piola_spaces_take_the_galerkin_fluid_alone():
    """A velocity mapped by Piola is assembled by the Galerkin Stokes and
    Navier-Stokes elements alone, and refuses conditions shifted with the
    equation until it maps them too."""
    patch = rectangle()
    space = MixedFunctionSpace.divergence_conforming(patch, piola=True)
    quadrature = gauss_quadrature(patch)
    source = np.zeros((quadrature.num_points, 2))
    prefix = 'invalid_piola_'

    with pytest.raises(ValueError, match='streamline-upwind'):
        NavierStokesElement(1., pressure_stabilization=True,
                            streamline_upwind=False)

    for element in (StokesElement(1., 3.), NavierStokesElement(1.),
                    NavierStokesElement(1., pressure_stabilization=True)):
        with pytest.raises(ValueError, match='Galerkin'):
            NonlinearProblem(element, space, quadrature, source,
                             petsc_options_prefix=prefix)

    fluid = StokesElement(1.)
    cell_types, fractions = classify_cells(patch, square())
    shifted = SkeletonNitscheCondition(fluid.u, patch, cell_types, square(),
                                       lambda x: np.zeros((len(x), 2)), 40.,
                                       source=lambda x: np.zeros((len(x), 2)))

    with pytest.raises(ValueError, match='component-wise'):
        LinearProblem(fluid, space, quadrature, source, cell_weights=fractions,
                      conditions=[shifted],
                      petsc_options_prefix=prefix).solve()


def test_invalid_nonlinear_time_steps():
    """Only a Navier-Stokes element steps in time in a nonlinear problem,
    by a positive step, and a steady problem has no previous solution."""
    patch = rectangle()
    quadrature = gauss_quadrature(patch)
    element = NavierStokesElement(1.5)
    space = FunctionSpace(patch, block_size=3)

    def body_force(points):
        return np.zeros((len(points), 2))

    with pytest.raises(TypeError, match='Navier-Stokes'):
        NonlinearProblem(PoissonElement(), FunctionSpace(patch), quadrature,
                         lambda x: np.zeros(len(x)), step=.1,
                         petsc_options_prefix='invalid_step_')

    with pytest.raises(ValueError, match='positive'):
        NonlinearProblem(element, space, quadrature, body_force, step=0.,
                         petsc_options_prefix='invalid_step_')

    steady = NonlinearProblem(element, space, quadrature, body_force,
                              petsc_options_prefix='invalid_step_')

    assert steady.previous is None

    with pytest.raises(ValueError, match='steady'):
        steady.previous = np.zeros((space.num_dofs, 3))


def test_invalid_elasticity():
    with pytest.raises(ValueError):
        ElasticityElement(0., .3)

    for nu in (-1., .5):
        with pytest.raises(ValueError):
            ElasticityElement(1., nu)

    patch = rectangle()
    element = ElasticityElement(1., .3)
    quadrature = gauss_quadrature(patch)
    force = np.zeros((quadrature.num_points, 2))

    # A field per component, though it gives each its own
    fields = MixedFunctionSpace([FunctionSpace(patch), FunctionSpace(patch)])

    with pytest.raises(ValueError):
        LinearProblem(element, fields, quadrature, force,
                      petsc_options_prefix='invalid_')

    # A solid has no pressure to fix, and a body-fitted one nothing to extend
    with pytest.raises(ValueError):
        LinearProblem(element, FunctionSpace(patch, block_size=2), quadrature,
                      force, pressure_reference=(1., 1.),
                      petsc_options_prefix='invalid_')

    with pytest.raises(TypeError):
        GhostPenalty(element.u, patch, [CellType.inside] * 6, .1)

    # The traction of Nitsche's method is that of small displacements
    zero = lambda x: np.zeros_like(x)
    space = FunctionSpace(patch, block_size=2)
    boundary = square()
    cell_types, _ = classify_cells(patch, boundary)

    for condition in (NitscheCondition(element.u, edges(patch), zero, 40.),
                      SkeletonNitscheCondition(element.u, patch, cell_types,
                                               boundary, zero, 40.)):
        with pytest.raises(ValueError, match='no Nitsche'):
            NonlinearProblem(element, space, quadrature, force,
                             conditions=[condition],
                             petsc_options_prefix='invalid_')


def test_invalid_equation_shifts():
    """A condition shifted with the equation takes a source only as
    derivatives of its order or as a function of the points, a source to
    interpolate only up to the degree of the patch, and holds the steady
    equation alone."""
    patch = iguana.create_rectangle(lengths=(2., 3.), elements=(8, 12),
                                    degrees=(3, 3))
    boundary = parallelogram()
    cell_types, fractions = classify_cells(patch, boundary)
    space = FunctionSpace(patch, [CellType.inside] * len(cell_types))
    quadrature = QuadratureDomain(patch, cell_types)

    for cell_type in (CellType.inside, CellType.cut, CellType.outside):
        quadrature.fill_gauss_legendre(cell_type, 4)

    element = PoissonElement()
    condition = SkeletonNitscheCondition(
        element.u, patch, cell_types, boundary, lambda x: x[:, 0], 320.,
        source=lambda x: np.zeros(len(x)))

    with pytest.raises(TypeError):
        Derivatives(0.)

    # Derivatives of one term at each point, though the order needs more
    with pytest.raises(ValueError):
        SkeletonNitscheCondition(
            element.u, patch, cell_types, boundary, lambda x: x[:, 0], 320.,
            source=Derivatives(lambda x, order: np.zeros((len(x), 1))))

    # The cubic patch has no fourth derivatives for a series of order six
    with pytest.raises(ValueError):
        SkeletonNitscheCondition(element.u, patch, cell_types, boundary,
                                 lambda x: x[:, 0], 320., order=6,
                                 source=lambda x: np.zeros(len(x)))

    with pytest.raises(ValueError):
        LinearProblem(element, space, quadrature,
                      np.zeros(quadrature.num_points), cell_weights=fractions,
                      conditions=[condition], step=.1,
                      petsc_options_prefix='invalid_shift_')


def test_backward_euler_steps_a_field_linear_in_time():
    """Backward Euler is exact for a field linear in time, and the space
    holds a field linear in space, so steps of u = t (b . x) from zero, its
    boundary values imposed by Nitsche's method, reproduce it at every
    step."""
    patch = rectangle()
    space = FunctionSpace(patch)
    element = PoissonElement()
    b = np.array([1., -2.])
    field = space.control_points @ b

    # du/dt = b . x, and the Laplacian vanishes
    condition = NitscheCondition(element.u, edges(patch),
                                 lambda x: np.zeros(len(x)), 40.)
    problem = LinearProblem(element, space, gauss_quadrature(patch),
                            lambda x: x @ b, conditions=[condition],
                            step=.1,
                            petsc_options_prefix='linear_in_time_')

    for time in np.arange(1, 11) / 10.:
        condition.values = lambda x, time=time: time * (x @ b)
        u = problem.solve()
        problem.previous = u

        assert np.allclose(u, time * field, rtol=0., atol=1e-12)


@pytest.mark.parametrize('kind', ['divergence_conforming', 'stabilized',
                                  'piola'])
def test_backward_euler_steps_a_navier_stokes_flow_linear_in_time(kind):
    """Backward Euler is exact for a field linear in time, and the spaces
    hold the flow u = t (x, −y) with p = −t² (x² + y²) / 2, whose
    convection the pressure gradient balances, so that the force is
    du/dt = (x, −y). Steps from rest, the velocity imposed on the sides by
    Nitsche's method, reproduce it at every step, the element taking the
    step as its reaction and the previous velocity riding in the source.
    So does the Galerkin element on the space whose velocity Piola
    maps."""
    patch = rectangle()
    stabilized = kind == 'stabilized'
    element = NavierStokesElement(1.5, pressure_stabilization=stabilized,
                                  streamline_upwind=kind != 'piola')
    space = (FunctionSpace(patch, block_size=3) if stabilized
             else MixedFunctionSpace.divergence_conforming(
                 patch, piola=kind == 'piola'))
    condition = NitscheCondition(element.u, edges(patch),
                                 lambda x: np.zeros((len(x), 2)),
                                 40. * element.viscosity)
    problem = NonlinearProblem(
        element, space, gauss_quadrature(patch), lambda x: x * [1., -1.],
        conditions=[condition], step=.1, pressure_reference=(1., 1.6),
        petsc_options_prefix=f'navier_stokes_in_time_{kind}_')

    # Newton's steps to round-off, with the default factorization
    problem.solver.setTolerances(rtol=1e-14, atol=1e-13, stol=0.)
    points = np.array([[.1, .2], [.7, 1.4], [1.3, 2.9], [1.9, .1]])
    squares = (points ** 2).sum(axis=1)

    for time in np.arange(1, 4) / 10.:
        condition.values = lambda x, time=time: time * x * [1., -1.]
        solution = problem.solve()
        problem.previous = solution
        p = trace_at_points(element.p, space, solution, points)

        assert np.allclose(trace_at_points(element.u, space, solution, points),
                           time * points * [1., -1.], rtol=0., atol=1e-12)
        assert np.allclose(p - p[0], -time ** 2 * (squares - squares[0]) / 2.,
                           rtol=0., atol=1e-11)

    # The body force stays the source, the previous velocity apart
    assert np.allclose(problem.source,
                       problem._quadrature.positions * [1., -1.])


def test_held_values_change_between_solves():
    """The values of the fixed entries change between solves, the entries
    staying held: the Laplace problem with u = x + y held on the boundary
    finds it, then 2 (x + y) once the values double, those given at the
    start left as they were."""
    patch = rectangle()
    space = FunctionSpace(patch)
    dofs = space.boundary_dofs
    field = space.control_points.sum(axis=1)
    values = field[dofs]
    problem = LinearProblem(PoissonElement(), space, gauss_quadrature(patch),
                            lambda x: np.zeros(len(x)), fixed=(dofs, values),
                            petsc_options_prefix='held_values_')

    assert np.allclose(problem.solve(), field, rtol=0., atol=1e-12)
    assert np.array_equal(problem.fixed_values, field[dofs])

    problem.fixed_values = 2. * field[dofs]

    assert np.allclose(problem.solve(), 2. * field, rtol=0., atol=1e-12)
    assert np.array_equal(values, field[dofs])

    with pytest.raises(ValueError):
        problem.fixed_values = field


def test_backward_euler_is_first_order_in_time():
    """For u = t^2 (b . x), imposed on the boundary, the space adds no
    error, so the error at time one is that of backward Euler, which halves
    with the time step."""
    patch = rectangle()
    space = FunctionSpace(patch)
    element = PoissonElement()
    b = np.array([1., -2.])
    field = space.control_points @ b
    errors = []

    for step in (.1, .05, .025):
        condition = NitscheCondition(element.u, edges(patch),
                                     lambda x: np.zeros(len(x)), 40.)
        problem = LinearProblem(element, space, gauss_quadrature(patch),
                                lambda x: np.zeros(len(x)),
                                conditions=[condition], step=step,
                                petsc_options_prefix='first_order_')

        # du/dt = 2 t (b . x), and the Laplacian vanishes
        for time in step * np.arange(1, round(1. / step) + 1):
            problem.source = lambda x, time=time: 2. * time * (x @ b)
            condition.values = lambda x, time=time: time**2 * (x @ b)
            problem.previous = problem.solve()

        errors.append(np.abs(problem.previous - field).max())

    assert errors[0] / errors[1] == pytest.approx(2., rel=.01)
    assert errors[1] / errors[2] == pytest.approx(2., rel=.01)


def test_petsc_options_set_up_the_solver():
    patch = rectangle()
    space = FunctionSpace(patch)
    quadrature = gauss_quadrature(patch)
    element = PoissonElement()
    b = np.array([1., -2.])
    condition = NitscheCondition(element.u, edges(patch), lambda x: x @ b,
                                 40.)

    def problem(prefix, options=None):
        return LinearProblem(element, space, quadrature,
                             np.ones(quadrature.num_points),
                             conditions=[condition],
                             petsc_options_prefix=prefix,
                             petsc_options=options)

    # An iterative solver, chosen by its options, converges to the solution
    # of the default factorization, within its tolerance
    direct = problem('direct_')
    iterative = problem('iterative_', {'ksp_type': 'gmres',
                                       'pc_type': 'jacobi',
                                       'ksp_rtol': 1e-12})

    assert direct.solver.getType() == 'preonly'
    assert iterative.solver.getType() == 'gmres'
    assert np.allclose(iterative.solve(), direct.solve(), rtol=0.,
                       atol=1e-9)

    # The options leave the database once applied, so another problem of
    # the same prefix takes the defaults
    assert not any(name.startswith('iterative_')
                   for name in PETSc.Options().getAll())
    assert problem('iterative_').solver.getType() == 'preonly'

    # A solver stopped before it converges fails the solve
    stopped = problem('stopped_', {'ksp_type': 'gmres', 'pc_type': 'none',
                                   'ksp_max_it': 1})

    with pytest.raises(RuntimeError):
        stopped.solve()


@pytest.mark.parametrize('linear_problem',
                         [poisson_problem, stokes_problem,
                          shifted_stokes_problem],
                         ids=['poisson', 'stokes', 'shifted_stokes'])
def test_newton_solves_a_linear_problem_in_one_step(linear_problem):
    """The residual of a linear problem is affine, with its tangent as the
    slope, so one Newton step finds the solution of the linear solver, from
    zero as from any guess, the pinned pressure staying zero."""
    arguments, keywords = linear_problem()
    expected = LinearProblem(*arguments, **keywords,
                             petsc_options_prefix='linear_').solve()
    problem = NonlinearProblem(*arguments, **keywords,
                               petsc_options_prefix='newton_')
    u = problem.solve()

    assert problem.solver.getIterationNumber() == 1
    assert np.allclose(u, expected, rtol=0., atol=1e-12)

    # The next solve starts from the solution, and from a guess off it
    # takes one step again, the residual and tangent taken away from zero
    assert np.array_equal(problem.guess, u)

    problem.guess = u + np.random.default_rng(0).standard_normal(u.shape)
    again = problem.solve()

    assert problem.solver.getIterationNumber() == 1
    assert np.allclose(again, expected, rtol=0., atol=1e-10)

    # The pressure of the function nearest the reference, whatever its
    # guess
    if 'pressure_reference' in keywords:
        space = arguments[1]
        nearest = np.argmin(np.linalg.norm(
            space.control_points - keywords['pressure_reference'], axis=1))

        assert u[nearest, 2] == 0.
        assert again[nearest, 2] == 0.


def test_petsc_options_set_up_the_nonlinear_solver():
    arguments, keywords = poisson_problem()

    def problem(prefix, options=None):
        return NonlinearProblem(*arguments, **keywords,
                                petsc_options_prefix=prefix,
                                petsc_options=options)

    # Newton's method with a line search factorizes each tangent by
    # default, and options choose the nonlinear solver and its linear one
    default = problem('default_').solver
    chosen = problem('chosen_', {'snes_type': 'newtontr',
                                 'ksp_type': 'gmres',
                                 'pc_type': 'jacobi'}).solver

    assert default.getType() == 'newtonls'
    assert default.getKSP().getType() == 'preonly'
    assert chosen.getType() == 'newtontr'
    assert chosen.getKSP().getType() == 'gmres'

    # The options leave the database once applied
    assert not any(name.startswith('chosen_')
                   for name in PETSc.Options().getAll())

    # A linear solver stopped before it converges fails the solve
    stopped = problem('stopped_', {'ksp_type': 'gmres', 'pc_type': 'none',
                                   'ksp_max_it': 1})

    with pytest.raises(RuntimeError):
        stopped.solve()


def garbage_entries(capfd):
    """Number of discarded PETSc objects still waiting to be freed, from the
    report PETSc prints."""
    capfd.readouterr()
    PETSc.garbage_view(PETSc.COMM_SELF)
    report = capfd.readouterr().out

    return int(re.search(r'Total entries: (\d+)', report).group(1))


@pytest.mark.parametrize('problem_type', [LinearProblem, NonlinearProblem],
                         ids=['linear', 'nonlinear'])
def test_rebuilding_a_problem_frees_those_discarded(problem_type, capfd):
    """A moving boundary builds a problem per step, so one discarded leaves
    Python at once and the next build or solve frees its PETSc objects,
    while what a caller kept of it goes on working."""
    arguments, keywords = poisson_problem()

    def build():
        return problem_type(*arguments, **keywords,
                            petsc_options_prefix='rebuilt_')

    problem = build()
    expected = problem.solve()
    A, b, solver = problem.A, problem.b, problem.solver

    # By its references alone, without a collection of cycles
    discarded = weakref.ref(problem)
    del problem

    assert discarded() is None

    # Each solve frees the problem its build replaced
    for _ in range(3):
        problem = build()
        problem.solve()

        assert garbage_entries(capfd) == 0

    # And a build alone frees one discarded before it
    del problem
    problem = build()

    assert garbage_entries(capfd) == 0

    # The kept solver finds the first solution again, a nonlinear one through
    # the assembly of a problem that is gone
    x = b.duplicate()
    x.zeroEntries()
    solver.solve(b if problem_type is LinearProblem else None, x)

    assert np.allclose(x.getArray(), expected, rtol=0., atol=1e-12)
    assert A.norm() > 0.
    assert A.getSize() == (b.getSize(), b.getSize())


def live_objects(path):
    """Number of PETSc objects of each class created and not yet destroyed,
    from the log PETSc writes to a file, once its logging has begun."""
    viewer = PETSc.Viewer().createASCII(str(path), comm=PETSc.COMM_SELF)
    PETSc.Log.view(viewer)
    viewer.destroy()
    table = path.read_text().split('Object Type')[1].split('=====')[0]

    return {name: int(created) - int(destroyed)
            for name, created, destroyed
            in re.findall(r'^\s*(\w[\w ]*?)\s+(\d+)\s+(\d+)', table, re.M)}


def test_rebuilding_a_stabilized_problem_leaves_no_objects_behind(tmp_path):
    """A moving boundary builds a nonlinear problem per step, each with its
    ghost penalties assembled once. Every discarded one frees all its PETSc
    objects, the tangent of its stabilizations included, so that the live
    objects of each class stay the same over fifty rebuilds."""
    PETSc.Log.begin()
    patch = iguana.create_rectangle(lengths=(2., 1.), elements=(16, 8))
    cell_types = [CellType.inside] * patch.grid.num_elements
    element = StokesElement(1.)
    space = MixedFunctionSpace.divergence_conforming(patch)
    quadrature = gauss_quadrature(patch)
    condition = NitscheCondition(element.u, edges(patch),
                                 lambda x: np.zeros((len(x), 2)), 40.)

    def solve():
        stabilizations = [
            GhostPenalty(element.u, patch, cell_types, .1, faces='global'),
            MixedGhostPenalty(element, patch, cell_types, .05,
                              faces='global')]
        NonlinearProblem(element, space, quadrature,
                         np.ones((quadrature.num_points, 2)),
                         conditions=[condition],
                         stabilizations=stabilizations,
                         pressure_reference=(1., .5),
                         petsc_options_prefix='rebuilt_stabilized_').solve()

    for _ in range(5):
        solve()

    log = tmp_path / 'log.txt'
    before = live_objects(log)

    for _ in range(50):
        solve()

    assert live_objects(log) == before


def test_invalid_arguments():
    patch = rectangle()
    space = FunctionSpace(patch)
    quadrature = gauss_quadrature(patch)
    ones = np.ones(quadrature.num_points)
    element = PoissonElement()
    prefix = 'invalid_'

    with pytest.raises(TypeError):
        LinearProblem('element', space, quadrature, ones,
                      petsc_options_prefix=prefix)

    with pytest.raises(TypeError):
        LinearProblem(element, 'space', quadrature, ones,
                      petsc_options_prefix=prefix)

    # A surface has no physical gradients for the Poisson element, and a
    # volume no conditions so far
    surface = iguana.create_surface(degrees=(1, 1),
                                    knots=([0., 0., 1., 1.],
                                           [0., 0., 1., 1.]),
                                    control_points=np.eye(4, 3))
    box = iguana.create_box(lengths=(1., 1., 1.), elements=(1, 1, 1))

    for other in (surface, box):
        with pytest.raises(TypeError):
            LinearProblem(element, FunctionSpace(other), quadrature, ones,
                          petsc_options_prefix=prefix)

    with pytest.raises(TypeError):
        LinearProblem(element, space, 'quadrature', ones,
                      petsc_options_prefix=prefix)

    # Neither another patch nor a refined grid numbers the cells as the
    # elements of the patch of the space
    with pytest.raises(ValueError):
        LinearProblem(element, space, gauss_quadrature(rectangle()), ones,
                      petsc_options_prefix=prefix)

    refined = QuadratureDomain(
        patch, grid=HierarchicalGrid(patch.degrees, patch.knots).refine([0]))
    refined.fill_gauss_legendre(CellType.inside, 3)

    with pytest.raises(ValueError):
        LinearProblem(element, space, refined, np.ones(refined.num_points),
                      petsc_options_prefix=prefix)

    # A column is not one value per point, however many rows it has
    with pytest.raises(ValueError):
        LinearProblem(element, space, quadrature, ones[:, np.newaxis],
                      petsc_options_prefix=prefix)

    # One weight short of the six cells
    with pytest.raises(ValueError):
        LinearProblem(element, space, quadrature, ones,
                      cell_weights=np.ones(5), petsc_options_prefix=prefix)

    # A previous solution belongs to a transient problem, whose step is
    # positive, and gives one coefficient per degree of freedom
    steady = LinearProblem(element, space, quadrature, ones,
                           petsc_options_prefix=prefix)

    assert steady.previous is None

    with pytest.raises(ValueError):
        steady.previous = np.zeros(space.num_dofs)

    with pytest.raises(ValueError):
        LinearProblem(element, space, quadrature, ones, step=0.,
                      petsc_options_prefix=prefix)

    transient = LinearProblem(element, space, quadrature, ones, step=.1,
                              petsc_options_prefix=prefix)

    with pytest.raises(ValueError):
        transient.previous = np.zeros(space.num_dofs - 1)

    # The space of a fluid holds the velocity and the pressure, its source
    # is the body force, its conditions act on its velocity, and its
    # pressure reference is a point
    fluid, velocity, body_force = stokes()
    vector = FunctionSpace(patch, block_size=3)
    force = body_force(quadrature.positions)

    with pytest.raises(ValueError):
        LinearProblem(element, vector, quadrature, ones,
                      petsc_options_prefix=prefix)

    with pytest.raises(ValueError):
        LinearProblem(fluid, space, quadrature, force,
                      petsc_options_prefix=prefix)

    with pytest.raises(ValueError):
        LinearProblem(fluid, vector, quadrature, ones,
                      petsc_options_prefix=prefix)

    field = NitscheCondition(element.u, edges(patch),
                             lambda x: np.zeros(len(x)), 40.)

    with pytest.raises(ValueError):
        LinearProblem(fluid, vector, quadrature, force, conditions=[field],
                      petsc_options_prefix=prefix)

    with pytest.raises(ValueError):
        LinearProblem(element, space, quadrature, ones,
                      pressure_reference=(1., 1.),
                      petsc_options_prefix=prefix)

    with pytest.raises(ValueError):
        LinearProblem(fluid, vector, quadrature, force,
                      pressure_reference=(1., 1., 1.),
                      petsc_options_prefix=prefix)

    # Walls hold a fluid on a divergence-conforming space alone
    for physics, unknowns, source in ((element, space, ones),
                                      (fluid, vector, force)):
        with pytest.raises(ValueError):
            LinearProblem(physics, unknowns, quadrature, source, walls=True,
                          petsc_options_prefix=prefix)

    for viscosity, stabilization in ((0., 3.), (1., 0.), (0., None)):
        with pytest.raises(ValueError):
            StokesElement(viscosity, stabilization)

    # A mixed space gives each unknown of the element a field of its own
    mixed = MixedFunctionSpace.divergence_conforming(patch)
    galerkin = StokesElement(1.5)

    with pytest.raises(ValueError):
        LinearProblem(element, mixed, quadrature, ones,
                      petsc_options_prefix=prefix)

    with pytest.raises(ValueError):
        LinearProblem(galerkin, MixedFunctionSpace(mixed.fields[:2]),
                      quadrature, force, petsc_options_prefix=prefix)

    # A field of several components has a coefficient per component
    stepped = LinearProblem(fluid, vector, quadrature, force, step=.1,
                            petsc_options_prefix=prefix)

    assert stepped.previous.shape == (vector.num_dofs, 3)

    with pytest.raises(ValueError):
        stepped.previous = np.zeros(3 * vector.num_dofs)

    # On a mixed space, the coefficients of each field
    mixed_stepped = LinearProblem(galerkin, mixed, quadrature, force,
                                  step=.1, petsc_options_prefix=prefix)
    previous = mixed_stepped.previous

    assert [field.shape for field in previous] == [
        (field.num_dofs,) for field in mixed.fields]

    mixed_stepped.previous = previous

    for wrong in (previous[:2], np.zeros(mixed.num_dofs)):
        with pytest.raises(ValueError):
            mixed_stepped.previous = wrong


@pytest.mark.parametrize('problem_type', [LinearProblem, NonlinearProblem],
                         ids=['linear', 'nonlinear'])
def test_fixed_entries_hold_their_values(problem_type):
    """The entries fixed hold their values through the solve, a strong
    condition on the boundary: the quadratic splines hold
    u = x (width - x) y (height - y), which vanishes on the boundary, so
    with its boundary functions held at zero the Poisson element finds it
    exactly, as does one Newton step."""
    width, height = 2., 3.
    patch = iguana.create_rectangle(lengths=(width, height), elements=(4, 3))
    space = FunctionSpace(patch)

    def source(points):
        x, y = points.T
        return 2. * (x * (width - x) + y * (height - y))

    held = space.boundary_dofs
    problem = problem_type(PoissonElement(), space, gauss_quadrature(patch),
                           source, fixed=(held, np.zeros(len(held))),
                           petsc_options_prefix='fixed_')
    u = problem.solve()

    along_x = width ** 2 * coefficients(patch.knots[0])
    along_y = height ** 2 * coefficients(patch.knots[1])

    assert np.allclose(u, np.kron(along_y, along_x), rtol=0., atol=1e-12)
    assert np.array_equal(u[held], np.zeros(len(held)))


def refined_rectangle():
    """Rectangle of sides 2 and 3 with quadratic elements, seven along x and
    six along y, refined around two elements and then around a fine one,
    so that the boxes of its levels are cut short at its far sides."""
    patch = iguana.create_rectangle(lengths=(2., 3.), elements=(7, 6))
    refined = patch.refine([10, 30])

    return refined.refine([np.flatnonzero(refined.grid.levels == 1)[0]])


def normal_velocity(space, velocity):
    """Entries of the normal component of a velocity on the sides of the
    patch of a divergence-conforming space, a rectangle from the origin,
    and their values for a linear velocity field, as a problem fixes them.
    The coefficients of a linear function on the coarse level are its values
    at the Greville points, and the truncated hierarchical functions
    preserve them."""
    lengths = space.patch.control_points.max(axis=0)
    entries, values = [], []

    for direction, (field, offset) in enumerate(zip(space.fields[:2],
                                                    space.offsets[:2])):
        basis = iguana.cpp.THBSpline2d(space.patch.grid._cpp_object,
                                       field.degrees)
        coarse = basis.level(0)
        abscissae = [np.array(coarse.axis(axis).knots) for axis in range(2)]
        abscissae = [np.convolve(knots, np.ones(degree) / degree,
                                 'valid')[1:-1]
                     for knots, degree in zip(abscissae, field.degrees)]
        along_x, along_y = np.meshgrid(*abscissae, indexing='ij')
        points = lengths * np.column_stack([along_x.ravel(order='F'),
                                            along_y.ravel(order='F')])
        coefficients = basis.coefficients(velocity(points)[:, [direction]])

        dofs = field.side_dofs(direction)
        entries.append(offset + dofs)
        values.append(coefficients[field.functions[dofs], 0])

    return np.concatenate(entries), np.concatenate(values)


def test_stokes_flow_on_a_refined_patch_is_exact():
    """The divergence-conforming space of a refined patch holds the linear
    flow u = (x, −y), which has no divergence and no shear, so with its
    normal velocity held on the sides the Galerkin Stokes element finds the
    flow exactly, with the pressure x + y of the body force (1, 1) up to
    the constant its reference fixes, the tangential traction being free."""
    patch = refined_rectangle()
    space = MixedFunctionSpace.divergence_conforming(patch)
    element = StokesElement(1.5)

    def velocity(points):
        return points * [1., -1.]

    quadrature = QuadratureDomain(patch)
    quadrature.fill_gauss_legendre(CellType.inside, 4)

    problem = LinearProblem(element, space, quadrature,
                            lambda points: np.ones((len(points), 2)),
                            fixed=normal_velocity(space, velocity),
                            pressure_reference=(0., 0.),
                            petsc_options_prefix='refined_')
    solution = problem.solve()

    points = np.array([[.1, .2], [.7, 1.4], [1.3, 2.9], [1.9, .1]])
    u = trace_at_points(element.u, space, solution, points)
    p = trace_at_points(element.p, space, solution, points)
    exact = points.sum(axis=1)

    assert [field.shape for field in solution] == [(space.fields[0].num_dofs,),
                                                   (space.fields[1].num_dofs,),
                                                   (space.fields[2].num_dofs,)]
    assert np.allclose(u, velocity(points), rtol=0., atol=1e-10)
    assert np.allclose(p - p[0], exact - exact[0], rtol=0., atol=1e-10)


def test_velocity_on_a_refined_patch_is_divergence_free():
    """The divergence of every velocity of the refined space lies in its
    pressure space, so the continuity equations make the velocity of a flow
    the space does not hold divergence-free at every point, with the
    normal velocity held at zero on the sides."""
    patch = refined_rectangle()
    space = MixedFunctionSpace.divergence_conforming(patch)
    element = StokesElement(1.5)

    quadrature = QuadratureDomain(patch)
    quadrature.fill_gauss_legendre(CellType.inside, 4)

    def body_force(points):
        x, y = points.T
        return np.column_stack([np.sin(y), np.cos(x)])

    entries, _ = normal_velocity(space, lambda points: points)
    problem = LinearProblem(element, space, quadrature, body_force,
                            fixed=(entries, np.zeros(len(entries))),
                            pressure_reference=(0., 0.),
                            petsc_options_prefix='divergence_free_')
    solution = problem.solve()

    # The trace of 2μ ε(u) − p I is 2μ div u − 2p in the plane
    points = quadrature.positions
    trace = sum(flux_at_points(element.u, space, solution, points,
                               np.tile(normal, (len(points), 1)))[:, axis]
                for axis, normal in enumerate(np.eye(2)))
    pressure = trace_at_points(element.p, space, solution, points)
    divergence = (trace + 2. * pressure) / (2. * element.viscosity)

    assert np.abs(trace_at_points(element.u, space, solution,
                                  points)).max() > .01
    assert np.abs(divergence).max() < 1e-12


@pytest.mark.parametrize('kind', ['poisson', 'stabilized', 'navier_stokes',
                                  'elasticity'])
def test_elements_on_a_refined_patch_hold_linear_fields(kind):
    """Each element assembles over the cells of a refined patch. With the
    values of a linear field held on the boundary, the Poisson element finds
    u = x + y without a source, the stabilized Stokes element of equal
    orders the flow u = (x, −y) with the pressure x + y of the body force
    (1, 1), the stabilized Navier-Stokes element the same flow with the
    force (1 + x, 1 + y) its convection adds, by Newton's method, and the
    elasticity element the displacement u = (x, y) without a load. Linear on
    the affine map, each field takes the control points of the patch as its
    coefficients."""
    patch = refined_rectangle()
    quadrature = QuadratureDomain(patch)
    quadrature.fill_gauss_legendre(CellType.inside, 4)
    scalar = FunctionSpace(patch)
    dofs = scalar.boundary_dofs
    x, y = scalar.control_points[dofs].T
    points = np.array([[.1, .2], [.7, 1.4], [1.3, 2.9], [1.9, .1]])
    keywords = {}

    if kind == 'poisson':
        element, space = PoissonElement(), scalar
        fixed = (dofs, x + y)
        source = np.zeros(quadrature.num_points)
        exact = points.sum(axis=1)
    elif kind in ('stabilized', 'navier_stokes'):
        if kind == 'stabilized':
            element = StokesElement(1.5, 3.)
            source = np.ones((quadrature.num_points, 2))
        else:
            element = NavierStokesElement(1.5, pressure_stabilization=True)
            source = 1. + quadrature.positions

        space = MixedFunctionSpace([FunctionSpace(patch) for _ in range(3)])
        fixed = (np.concatenate([dofs, space.offsets[1] + dofs]),
                 np.concatenate([x, -y]))
        exact = points * [1., -1.]
        keywords['pressure_reference'] = (0., 0.)
    else:
        element = ElasticityElement(young_modulus=2., poisson_ratio=.3)
        space = FunctionSpace(patch, block_size=2)
        fixed = (np.concatenate([2 * dofs, 2 * dofs + 1]),
                 np.concatenate([x, y]))
        source = np.zeros((quadrature.num_points, 2))
        exact = points

    problem_type = (NonlinearProblem if kind == 'navier_stokes'
                    else LinearProblem)
    problem = problem_type(element, space, quadrature, source, fixed=fixed,
                           petsc_options_prefix=f'refined_{kind}_',
                           **keywords)
    solution = problem.solve()

    assert np.allclose(trace_at_points(element.u, space, solution, points),
                       exact, rtol=0., atol=1e-10)

    if kind in ('stabilized', 'navier_stokes'):
        p = trace_at_points(element.p, space, solution, points)
        sums = points.sum(axis=1)

        assert np.allclose(p - p[0], sums - sums[0], rtol=0., atol=1e-10)


@pytest.mark.parametrize('method', ['multipliers', 'nitsche', 'mixed'])
def test_stokes_flow_on_a_refined_patch_by_the_shifted_boundary_method(
        method):
    """On a patch refined around the cells the square cuts, where the
    weights jump across faces between fine cells and the ghost faces lie
    between fine and coarse cells too, the generalized shifted boundary
    method finds the flow in the square exactly: by multipliers on the
    faces of a divergence-conforming space, or by Nitsche's method with
    ghost penalties on the velocity and the pressure of the stabilized
    element, or on the velocity and the divergence of the Galerkin one."""
    coarse = iguana.create_rectangle(lengths=(2., 3.), elements=(6, 6))
    boundary = square()
    coarse_types, _ = classify_cells(coarse, boundary)
    patch = coarse.refine([cell for cell, cell_type in enumerate(coarse_types)
                           if cell_type == CellType.cut])
    cell_types, fractions = classify_cells(patch, boundary)
    stabilized, velocity, body_force = stokes()

    assert patch.grid.num_levels == 2

    quadrature = QuadratureDomain(patch, cell_types)

    for cell_type in (CellType.inside, CellType.cut, CellType.outside):
        quadrature.fill_gauss_legendre(cell_type, 4)

    if method == 'nitsche':
        element = stabilized
        space = FunctionSpace(patch, block_size=3)
    else:
        element = StokesElement(stabilized.viscosity)
        space = MixedFunctionSpace.divergence_conforming(patch)

    penalty = 40. * element.viscosity

    if method == 'multipliers':
        condition = SkeletonMultiplierCondition(element.u, patch, cell_types,
                                                boundary, velocity, penalty)
    else:
        condition = SkeletonNitscheCondition(element.u, patch, cell_types,
                                             boundary, velocity, penalty)

    if method == 'mixed':
        ghosts = [GhostPenalty(element.u, patch, cell_types, .1),
                  MixedGhostPenalty(element, patch, cell_types, .1)]
    else:
        ghosts = [GhostPenalty(trace, patch, cell_types, .1)
                  for trace in (element.u, element.p)]

    solution = LinearProblem(element, space, quadrature, body_force,
                             cell_weights=fractions, conditions=[condition],
                             stabilizations=ghosts,
                             pressure_reference=(1., 1.75),
                             petsc_options_prefix=f'refined_{method}_').solve()

    # Points of the square, where the flow is physical
    points = np.array(list(itertools.product(np.linspace(.55, 1.45, 7),
                                             np.linspace(1.3, 2.2, 7))))
    computed = trace_at_points(element.u, space, solution, points)

    assert np.abs(computed - velocity(points)).max() < 1e-9


def test_refined_patch_takes_no_shift_with_the_equation():
    """The shift rewritten with the equation interpolates the source on
    tensor-product patches alone, so a condition across the faces of a
    refined patch refuses a source, and a problem on it refuses a condition
    of another patch or a quadrature on another grid."""
    patch = refined_rectangle()
    cell_types = [CellType.inside] * patch.grid.num_elements
    space = MixedFunctionSpace.divergence_conforming(patch)
    quadrature = QuadratureDomain(patch)
    quadrature.fill_gauss_legendre(CellType.inside, 4)
    element = StokesElement(1.5)
    prefix = 'unsupported_'

    def body_force(points):
        return np.ones((len(points), 2))

    with pytest.raises(TypeError, match='refined'):
        SkeletonNitscheCondition(element.u, patch, cell_types, square(),
                                 [0., 0.], 40., source=body_force)

    # A condition on the coarse patch
    coarse = iguana.create_rectangle(lengths=(2., 3.), elements=(7, 6))
    condition = NitscheCondition(element.u, edges(coarse),
                                 lambda points: np.zeros((len(points), 2)),
                                 40.)

    with pytest.raises(ValueError, match='patch of the space'):
        LinearProblem(element, space, quadrature, body_force,
                      conditions=[condition], petsc_options_prefix=prefix)

    unrefined = QuadratureDomain(coarse)
    unrefined.fill_gauss_legendre(CellType.inside, 4)

    with pytest.raises(ValueError):
        LinearProblem(element, space, unrefined, body_force,
                      petsc_options_prefix=prefix)
