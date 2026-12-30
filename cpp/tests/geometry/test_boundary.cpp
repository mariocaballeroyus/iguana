/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguana/iguana.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>

namespace
{

using iguana::BSpline;
using iguana::Boundary;
using iguana::PointMatrix;
using iguana::TensorBSpline;
using iguana::TensorNURBS;

constexpr double radius = 2.;

constexpr double pi = std::numbers::pi;

/// @brief Circle of the radius around the origin, counterclockwise from
///        (radius, 0), as four quadratic arcs joined at double knots
Boundary<double, 2>::Face circle()
{
    const double corner = std::sqrt(.5);
    const TensorBSpline<double, 1> bspline({BSpline<double>(
        2, {0., 0., 0., .25, .25, .5, .5, .75, .75, 1., 1., 1.})});

    Eigen::VectorXd weights(9);
    weights << 1., corner, 1., corner, 1., corner, 1., corner, 1.;

    PointMatrix<double, 2> points(9, 2);
    points << 1., 0.,
              1., 1.,
              0., 1.,
             -1., 1.,
             -1., 0.,
             -1., -1.,
              0., -1.,
              1., -1.,
              1., 0.;

    return {TensorNURBS<double, 1>(bspline, weights), radius * points};
}

/// @brief Half of a cylinder of the radius around the z axis, of unit
///        height, with the angle along the first direction and the height
///        along the second
Boundary<double, 3>::Face half_cylinder()
{
    const double corner = std::sqrt(.5);
    const TensorBSpline<double, 2> bspline(
        {BSpline<double>(2, {0., 0., 0., .5, .5, 1., 1., 1.}),
         BSpline<double>(1, {0., 0., 1., 1.})});

    Eigen::VectorXd weights(10);
    weights << 1., corner, 1., corner, 1.,
               1., corner, 1., corner, 1.;

    PointMatrix<double, 3> points(10, 3);
    points << radius, 0., 0.,
              radius, radius, 0.,
              0., radius, 0.,
             -radius, radius, 0.,
             -radius, 0., 0.,
              radius, 0., 1.,
              radius, radius, 1.,
              0., radius, 1.,
             -radius, radius, 1.,
             -radius, 0., 1.;

    return {TensorNURBS<double, 2>(bspline, weights), points};
}

/// @brief Straight face from one point to another, a line of degree one
Boundary<double, 2>::Face segment(const Eigen::RowVector2d& from,
                                  const Eigen::RowVector2d& to)
{
    PointMatrix<double, 2> points(2, 2);
    points << from, to;

    const TensorBSpline<double, 1> line(
        {BSpline<double>(1, {0., 0., 1., 1.})});

    return {TensorNURBS<double, 1>(line, Eigen::Vector2d::Ones()), points};
}

/**
 * @brief Largest difference between the normals of a face and its radial
 *        directions times its sign, at points of every element of the face
 *
 * The radial direction leaves the origin in the plane and the z axis in
 * space, which is the outward normal of the circle and of the cylinder
 */
template<std::size_t n>
double radial_error(const Boundary<double, n>& boundary, int face)
{
    constexpr std::size_t d = n - 1;
    const typename Boundary<double, n>::Face& patch = boundary.face(face);
    const TensorNURBS<double, d>& basis = patch.basis();

    Eigen::MatrixXd values;
    std::array<Eigen::MatrixXd, d> gradients;
    Eigen::VectorXi actives;
    PointMatrix<double, n> positions;
    PointMatrix<double, n> normals;
    double error = 0.;

    const iguana::TensorGrid<double, d>& grid = basis.grid();

    for (int element = 0; element < grid.num_elements(); ++element) {
        // Points at a different fraction of the element in each direction
        const std::array fractions{.2, .5, .8};
        Eigen::MatrixXd points(fractions.size(), d);

        for (std::size_t direction = 0; direction < d; ++direction) {
            const double start = grid.element_start(element)[direction];
            const double width = grid.element_end(element)[direction] - start;

            for (std::size_t point = 0; point < fractions.size(); ++point)
                points(point, direction) =
                    start + fractions[(point + direction) % 3] * width;
        }

        basis.active_on_element(element, actives);
        basis.grad_on_element(element, points, values, gradients);
        patch.position_on_element(actives, values, positions);
        boundary.normal_on_element(face, actives, gradients, normals);

        PointMatrix<double, n> radial = positions;

        if constexpr (n == 3)
            radial.col(2).setZero();

        radial.rowwise().normalize();
        error = std::max(error,
                         (normals - boundary.sign(face) * radial)
                             .cwiseAbs().maxCoeff());
    }

    return error;
}

/// @brief Patch of one bilinear element stretching the unit square onto a
///        box of the plane, from its lowest corner and with its sizes
iguana::Patch<TensorBSpline<double, 2>, 2> box(
    const Eigen::RowVector2d& corner, const Eigen::RowVector2d& sizes)
{
    const BSpline<double> unit(1, {0., 0., 1., 1.});
    const TensorBSpline<double, 2> basis({unit, unit});

    // The corners, with the first direction running fastest
    PointMatrix<double, 2> corners(4, 2);
    corners << 0., 0.,
               1., 0.,
               0., 1.,
               1., 1.;
    corners = corners.array().rowwise() * sizes.array();
    corners.rowwise() += corner;

    return {basis, corners};
}

/// @brief Patch of one bilinear element mapped onto itself, so that its
///        parameters are positions in the plane
iguana::Patch<TensorBSpline<double, 2>, 2> identity()
{
    return box({0., 0.}, {1., 1.});
}

} // namespace

TEST_CASE("Boundary requires one sign per face, each 1 or -1", "[boundary]")
{
    using Curves = Boundary<double, 2>;

    const std::vector<Curves::Face> faces{circle()};

    REQUIRE_THROWS_AS(Curves(faces, std::vector<int>(2, 1)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(Curves(faces, std::vector<int>(1, 0)),
                      std::invalid_argument);
}

TEST_CASE("Normals of a circle point out of it, and into it with sign -1",
          "[boundary]")
{
    const Boundary<double, 2> boundary({circle(), circle()}, {1, -1});

    REQUIRE(radial_error(boundary, 0) < 1e-14);
    REQUIRE(radial_error(boundary, 1) < 1e-14);
}

TEST_CASE("Normals of a cylinder point radially out of it", "[boundary]")
{
    const Boundary<double, 3> boundary({half_cylinder()}, {1});

    REQUIRE(radial_error(boundary, 0) < 1e-14);
}

TEST_CASE("Points project onto the closest point of a circle",
          "[boundary]")
{
    // The circle moved far from the origin, where the coordinates are large
    // against the radius
    const Eigen::RowVector2d center(1000., -500.);
    const Boundary<double, 2>::Face around_origin = circle();
    const Boundary<double, 2> boundary(
        {{around_origin.basis(),
          around_origin.coefficients().rowwise() + center}},
        {1});

    // Points inside and outside, in every quadrant
    PointMatrix<double, 2> points(12, 2);
    Eigen::Index row = 0;

    for (const double distance : {.5, 1.7, 3.5})
        for (const double angle : {.4, 2.2, 4., 5.9})
            points.row(row++) =
                center
                + distance * Eigen::RowVector2d(std::cos(angle),
                                                std::sin(angle));

    const iguana::BoundaryProjection<double> projection =
        iguana::project_closest_points(identity(), boundary, points);

    for (Eigen::Index point = 0; point < points.rows(); ++point) {
        const Eigen::RowVector2d radial =
            (points.row(point) - center).normalized();

        // The arc of each quadrant spans a quarter of the parameters
        const double angle = std::atan2(radial(1), radial(0));
        const double turn = angle < 0. ? angle + 2. * pi : angle;
        const double quadrant = std::floor(turn / (pi / 2.));

        REQUIRE((projection.positions.row(point) - (center + radius * radial))
                    .norm() < 1e-12);
        REQUIRE((projection.normals.row(point) - radial).norm() < 1e-12);
        REQUIRE(projection.faces(point) == 0);
        REQUIRE(std::floor(4. * projection.parameters(point)) == quadrant);
    }
}

TEST_CASE("Points project onto the sides and corners of a square",
          "[boundary]")
{
    using Curves = Boundary<double, 2>;

    // The unit square, counterclockwise from the origin
    const Curves square(
        {segment({0., 0.}, {1., 0.}), segment({1., 0.}, {1., 1.}),
         segment({1., 1.}, {0., 1.}), segment({0., 1.}, {0., 0.})},
        {1, 1, 1, 1});

    // Off a corner, inside near a side, and outside below another
    PointMatrix<double, 2> points(3, 2);
    points << 1.3, 1.2,
              .4, .9,
              .25, -.5;

    const iguana::BoundaryProjection<double> projection =
        iguana::project_closest_points(identity(), square, points);

    // The corner is found first at the end of the right side, whose normal
    // it takes
    PointMatrix<double, 2> positions(3, 2);
    positions << 1., 1.,
                 .4, 1.,
                 .25, 0.;

    PointMatrix<double, 2> normals(3, 2);
    normals << 1., 0.,
               0., 1.,
               0., -1.;

    REQUIRE((projection.positions - positions).cwiseAbs().maxCoeff() < 1e-15);
    REQUIRE((projection.normals - normals).cwiseAbs().maxCoeff() < 1e-15);
    REQUIRE(projection.faces == Eigen::Vector3i(1, 2, 0));

    // A boundary without faces, or with a face whose knots are not clamped,
    // has nothing to project onto
    const TensorBSpline<double, 1> unclamped(
        {BSpline<double>(1, {0., 1., 2., 3.})});
    PointMatrix<double, 2> ends(2, 2);
    ends << 0., 0., 1., 0.;

    const Curves open({{TensorNURBS<double, 1>(unclamped,
                                               Eigen::Vector2d::Ones()),
                        ends}},
                      {1});

    REQUIRE_THROWS_AS(
        iguana::project_closest_points(identity(), Curves({}, {}), points),
        std::invalid_argument);
    REQUIRE_THROWS_AS(iguana::project_closest_points(identity(), open, points),
                      std::invalid_argument);
}

TEST_CASE("The distance vectors of a projection lie in the parameters of "
          "its patch", "[boundary]")
{
    // A patch stretching the unit square onto [10, 14] x [5, 6], in the
    // middle of which lies the circle
    const Eigen::RowVector2d corner(10., 5.);
    const Eigen::RowVector2d sizes(4., 1.);
    const iguana::Patch<TensorBSpline<double, 2>, 2> stretched =
        box(corner, sizes);

    const Eigen::RowVector2d center(12., 5.5);
    const Boundary<double, 2>::Face around_origin = circle();
    const Boundary<double, 2> boundary(
        {{around_origin.basis(),
          around_origin.coefficients().rowwise() + center}},
        {1});

    // Points of the parameter space inside and outside the circle, none at
    // its center
    PointMatrix<double, 2> points(4, 2);
    points << .1, .2,
              .35, .8,
              .6, .5,
              .9, .2;

    const iguana::BoundaryProjection<double> projection =
        iguana::project_closest_points(stretched, boundary, points);

    // The points keep their place in the plane, the closest points lie on
    // the circle along the radii, and the map carries each point moved by
    // its distance vector onto its closest point
    for (Eigen::Index point = 0; point < points.rows(); ++point) {
        const Eigen::RowVector2d position =
            corner + points.row(point).cwiseProduct(sizes);
        const Eigen::RowVector2d radial = (position - center).normalized();
        const Eigen::RowVector2d closest =
            points.row(point) + projection.distances.row(point);

        REQUIRE((projection.points.row(point) - position).norm() < 1e-14);
        REQUIRE((projection.positions.row(point) - (center + radius * radial))
                    .norm() < 1e-12);
        REQUIRE((corner + closest.cwiseProduct(sizes)
                 - projection.positions.row(point)).norm() < 1e-12);
    }

    // So on the map of a disk around the circle, which maps the points and
    // pulls the closest points back
    const iguana::Patch<TensorBSpline<double, 2>, 2> disk(
        stretched.basis(), iguana::MappingDisk<double>({12.3, 5.2}, 3.));
    const iguana::BoundaryProjection<double> on_disk =
        iguana::project_closest_points(disk, boundary, points);
    const PointMatrix<double, 2> moved = points + on_disk.distances;
    PointMatrix<double, 2> positions;
    PointMatrix<double, 2> closest;
    disk.map_points(points, positions);
    disk.map_points(moved, closest);

    for (Eigen::Index point = 0; point < points.rows(); ++point) {
        const Eigen::RowVector2d radial =
            (positions.row(point) - center).normalized();

        REQUIRE((on_disk.positions.row(point) - (center + radius * radial))
                    .norm() < 1e-12);
        REQUIRE((closest.row(point) - on_disk.positions.row(point)).norm()
                < 1e-12);
    }

    // A map that is neither affine nor that of a disk, one corner of the box
    // moved away
    PointMatrix<double, 2> bent = stretched.coefficients();
    bent(3, 0) += .5;
    const iguana::Patch<TensorBSpline<double, 2>, 2> curved(
        stretched.basis(), bent);

    REQUIRE_THROWS_AS(iguana::project_closest_points(curved, boundary, points),
                      std::invalid_argument);
}
