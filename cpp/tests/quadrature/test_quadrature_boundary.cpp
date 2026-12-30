/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguana/iguana.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

#include <Eigen/Geometry>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

namespace
{

using Catch::Matchers::WithinAbs;
using iguana::BSpline;
using iguana::Boundary;
using iguana::KnotVector;
using iguana::PointMatrix;
using iguana::TensorBSpline;
using iguana::TensorGrid;
using iguana::TensorNURBS;

using iguana::CellType;
using Embedded = iguana::EmbeddedBoundary<double, 2>;
using Face = Boundary<double, 2>::Face;
using Gauss = iguana::GaussLegendre<double, 1>;
using Quadrature = iguana::QuadratureBoundary<double, 2>;
using Region = iguana::Patch<TensorBSpline<double, 2>, 2>;
using Surrogate = iguana::SurrogateBoundary<double, 2>;

/// @brief Patch of linear elements between breaks in each direction,
///        mapped onto itself so that its parameters are its coordinates
Region patch_of(const std::vector<double>& first,
                const std::vector<double>& second)
{
    const auto knots = [](const std::vector<double>& breaks) {
        std::vector<double> values{breaks.front()};
        values.insert(values.end(), breaks.begin(), breaks.end());
        values.push_back(breaks.back());

        return KnotVector<double>(1, values);
    };

    const TensorBSpline<double, 2> basis(
        TensorGrid<double, 2>({knots(first), knots(second)}));

    // The control points of linear functions lie at the breaks
    PointMatrix<double, 2> points(basis.num_functions(), 2);

    for (std::size_t row = 0; row < second.size(); ++row)
        for (std::size_t column = 0; column < first.size(); ++column)
            points.row(static_cast<Eigen::Index>(
                column + first.size() * row)) << first[column], second[row];

    return {basis, points};
}

/// @brief Straight face from one point to another
Face segment(const Eigen::RowVector2d& from, const Eigen::RowVector2d& to)
{
    PointMatrix<double, 2> points(2, 2);
    points << from, to;

    const TensorBSpline<double, 1> bspline(
        {BSpline<double>(1, {0., 0., 1., 1.})});

    return {TensorNURBS<double, 1>(bspline, Eigen::Vector2d::Ones()), points};
}

/// @brief Circle of radius two around a center, counterclockwise, as four
///        quadratic arcs joined at double knots
Face circle(const Eigen::RowVector2d& center)
{
    const double corner = std::sqrt(.5);

    Eigen::VectorXd weights(9);
    weights << 1., corner, 1., corner, 1., corner, 1., corner, 1.;

    PointMatrix<double, 2> points(9, 2);
    points << 2., 0.,
              2., 2.,
              0., 2.,
             -2., 2.,
             -2., 0.,
             -2., -2.,
              0., -2.,
              2., -2.,
              2., 0.;
    points.rowwise() += center;

    const TensorBSpline<double, 1> bspline({BSpline<double>(
        2, {0., 0., 0., .25, .25, .5, .5, .75, .75, 1., 1., 1.})});

    return {TensorNURBS<double, 1>(bspline, weights), points};
}

/// @brief Map of the disk of radius 1.5 about (0.3, -0.2) on nine by nine
///        quadratic elements of the unit square
iguana::Patch<TensorBSpline<double, 2>, 2> disk()
{
    std::vector<double> knots{0., 0., 0.};

    for (int element = 1; element < 9; ++element)
        knots.push_back(element / 9.);

    knots.insert(knots.end(), {1., 1., 1.});

    const BSpline<double> along(2, knots);

    return {TensorBSpline<double, 2>({along, along}),
            iguana::MappingDisk<double>({.3, -.2}, 1.5)};
}

/// @brief Corners of the square of side 0.9 turned by 0.3 about
///        (0.45, -0.1) inside the disk, counterclockwise from the lowest
std::array<Eigen::RowVector2d, 4> turned_corners()
{
    const Eigen::Rotation2Dd turn(.3);
    const std::array<Eigen::Vector2d, 4> unit{
        Eigen::Vector2d(-1., -1.), Eigen::Vector2d(1., -1.),
        Eigen::Vector2d(1., 1.), Eigen::Vector2d(-1., 1.)};
    std::array<Eigen::RowVector2d, 4> corners;

    for (std::size_t corner = 0; corner < 4; ++corner)
        corners[corner] =
            (Eigen::Vector2d(.45, -.1) + .45 * (turn * unit[corner]))
                .transpose();

    return corners;
}

} // namespace

TEST_CASE("Weights and normals integrate over a polygon exactly",
          "[quadrature_boundary]")
{
    // A tilted quadrilateral, counterclockwise, one face per side, across
    // uneven elements
    const std::array<Eigen::RowVector2d, 4> vertices{
        Eigen::RowVector2d(-2.5, -2.2), Eigen::RowVector2d(2.6, -1.4),
        Eigen::RowVector2d(1.9, 2.5), Eigen::RowVector2d(-1.7, 1.8)};

    std::vector<Face> faces;
    double area = 0.;

    for (std::size_t side = 0; side < 4; ++side) {
        const Eigen::RowVector2d& from = vertices[side];
        const Eigen::RowVector2d& to = vertices[(side + 1) % 4];

        faces.push_back(segment(from, to));
        area += (from(0) * to(1) - to(0) * from(1)) / 2.;
    }

    const Embedded embedded(patch_of({-3., -1., .5, 3.}, {-3., -1.5, 1., 3.}),
                            Boundary<double, 2>(faces, {1, 1, 1, 1}));
    const Quadrature quadrature(embedded, Gauss(2));

    // The weights of each face add up to its length, and the flux of the
    // position, whose divergence is two, to twice the area
    std::array<double, 4> lengths{};
    double flux = 0.;

    for (int point = 0; point < quadrature.num_points(); ++point) {
        const double weight = quadrature.weights()(point);
        const std::size_t side =
            static_cast<std::size_t>(quadrature.faces()(point));

        lengths[side] += weight;
        flux += weight * quadrature.points().row(point).dot(
                             quadrature.normals().row(point));
    }

    for (std::size_t side = 0; side < 4; ++side)
        REQUIRE_THAT(lengths[side],
                     WithinAbs((vertices[(side + 1) % 4] - vertices[side])
                                   .norm(),
                               1e-14));

    REQUIRE_THAT(flux, WithinAbs(2. * area, 1e-13));
}

TEST_CASE("Points are grouped by the elements holding a piece",
          "[quadrature_boundary]")
{
    // The circle misses the middle element, which lies inside it
    const Region square = patch_of({-3., -1., .5, 3.}, {-3., -1.5, 1., 3.});
    const TensorGrid<double, 2>& grid = square.basis().grid();
    const Embedded embedded(
        square, Boundary<double, 2>({circle({.3, -.2})}, {1}));

    const Gauss rule(3);
    const Quadrature quadrature(embedded, rule);

    // Elements holding a piece, in increasing order
    std::vector<int> held;

    for (int element = 0; element < grid.num_elements(); ++element)
        if (!embedded.pieces_on_element(element).empty())
            held.push_back(element);

    // Corners of each element of the grid
    const std::size_t num_elements =
        static_cast<std::size_t>(grid.num_elements());
    std::vector<std::array<double, 2>> starts(num_elements);
    std::vector<std::array<double, 2>> ends(num_elements);

    for (int element = 0; element < grid.num_elements(); ++element) {
        const std::size_t index = static_cast<std::size_t>(element);
        starts[index] = grid.element_start(element);
        ends[index] = grid.element_end(element);
    }

    REQUIRE(held.size() == 8);
    REQUIRE(quadrature.num_elements() == 8);

    // Each element holds the whole rule on each of its pieces, all inside
    // it
    for (int position = 0; position < quadrature.num_elements(); ++position) {
        const int element = quadrature.elements()(position);
        const std::size_t index = static_cast<std::size_t>(element);
        const int first = quadrature.offsets()(position);
        const int count = quadrature.offsets()(position + 1) - first;
        const int num_pieces =
            static_cast<int>(embedded.pieces_on_element(element).size());

        REQUIRE(element == held[static_cast<std::size_t>(position)]);
        REQUIRE(count == num_pieces * rule.num_points());

        for (int point = first; point < first + count; ++point)
            for (std::size_t axis = 0; axis < 2; ++axis) {
                const double coordinate = quadrature.points()(
                    point, static_cast<Eigen::Index>(axis));

                REQUIRE(coordinate >= starts[index][axis]);
                REQUIRE(coordinate <= ends[index][axis]);
            }
    }
}

TEST_CASE("Points of a circle lie on it, with normals pointing away from "
          "its center", "[quadrature_boundary]")
{
    const Eigen::RowVector2d center(.3, -.2);
    const Embedded embedded(
        patch_of({-3., -1., .5, 3.}, {-3., -1.5, 1., 3.}),
        Boundary<double, 2>({circle(center)}, {1}));
    const Quadrature quadrature(embedded, Gauss(8));

    for (int point = 0; point < quadrature.num_points(); ++point) {
        const Eigen::RowVector2d radial =
            (quadrature.points().row(point) - center) / 2.;

        REQUIRE((radial - quadrature.normals().row(point)).norm() < 1e-14);
    }

    // The length element of the arcs varies along them
    REQUIRE_THAT(quadrature.weights().sum(),
                 WithinAbs(4. * std::numbers::pi, 1e-12));
}

TEST_CASE("Each point keeps its parameter on its face",
          "[quadrature_boundary]")
{
    // On a segment from one vertex to the next, the parameter places the
    // point between them
    const std::array<Eigen::RowVector2d, 3> vertices{
        Eigen::RowVector2d(-2.5, -2.2), Eigen::RowVector2d(2.6, -1.4),
        Eigen::RowVector2d(-.2, 2.5)};

    std::vector<Face> faces;

    for (std::size_t side = 0; side < 3; ++side)
        faces.push_back(segment(vertices[side], vertices[(side + 1) % 3]));

    const Embedded embedded(patch_of({-3., -1., .5, 3.}, {-3., -1.5, 1., 3.}),
                            Boundary<double, 2>(faces, {1, 1, 1}));
    const Quadrature on_curves(embedded, Gauss(3));

    for (int point = 0; point < on_curves.num_points(); ++point) {
        const std::size_t side =
            static_cast<std::size_t>(on_curves.faces()(point));
        const Eigen::RowVector2d along =
            vertices[(side + 1) % 3] - vertices[side];

        REQUIRE((on_curves.points().row(point) - vertices[side]
                 - on_curves.parameters()(point) * along)
                    .norm()
                < 1e-14);
    }

    // On a face of a surrogate boundary, it is the coordinate along it,
    // across its normal
    const TensorGrid<double, 2> grid(
        {KnotVector<double>(1, {0., 0., .4, 1., 1.}),
         KnotVector<double>(1, {0., 0., .3, 1., 1.})});
    const Surrogate surrogate(grid, iguana::CellClassification<double, 2>(
                                        std::vector<CellType>(
                                            4, CellType::inside)));
    const Quadrature on_cells(surrogate, Gauss(2));

    for (int point = 0; point < on_cells.num_points(); ++point) {
        const Eigen::Index along = on_cells.normals()(point, 0) == 0. ? 0 : 1;

        REQUIRE(on_cells.parameters()(point)
                == on_cells.points()(point, along));
    }
}

TEST_CASE("On the map of a disk, the points pulled back give the length, "
          "the area and the normals of the faces in the plane",
          "[quadrature_boundary]")
{
    const Region patch = disk();
    const std::array<Eigen::RowVector2d, 4> corners = turned_corners();
    std::vector<Face> faces;

    for (std::size_t side = 0; side < 4; ++side)
        faces.push_back(segment(corners[side], corners[(side + 1) % 4]));

    const Embedded embedded(patch, Boundary<double, 2>(faces, {1, 1, 1, 1}));
    const Quadrature quadrature(embedded, Gauss(3));

    // Weights and normals in the plane through the map, by Nanson's formula
    const iguana::MappingDisk<double>& map = *patch.disk();
    std::array<PointMatrix<double, 2>, 2> tangents;
    Eigen::VectorXd measures;
    PointMatrix<double, 2> normals;
    PointMatrix<double, 2> positions;
    map.tangents(quadrature.points(), tangents);
    map.positions(quadrature.points(), positions);
    Region::boundary_measure_on_element(tangents, quadrature.normals(),
                                        measures);
    Region::physical_normal_on_element(tangents, quadrature.normals(),
                                       normals);
    const Eigen::VectorXd weights =
        quadrature.weights().cwiseProduct(measures);

    // The perimeter and, by the divergence theorem, the area of the square
    const Eigen::RowVector2d centre(.45, -.1);
    const Eigen::VectorXd flux =
        (positions.rowwise() - centre).cwiseProduct(normals).rowwise().sum();

    REQUIRE_THAT(weights.sum(), WithinAbs(3.6, 1e-13));
    REQUIRE_THAT(flux.dot(weights) / 2., WithinAbs(.81, 1e-13));

    // Each normal is that of its side, out of the square
    for (int point = 0; point < quadrature.num_points(); ++point) {
        const std::size_t side =
            static_cast<std::size_t>(quadrature.faces()(point));
        const Eigen::RowVector2d along =
            corners[(side + 1) % 4] - corners[side];
        const Eigen::RowVector2d outward =
            Eigen::RowVector2d(along(1), -along(0)).normalized();

        REQUIRE((normals.row(point) - outward).norm() < 1e-14);
    }
}

TEST_CASE("A surrogate boundary carries a rule on each face of its cells",
          "[quadrature_boundary]")
{
    // Four by three elements over uneven spans, the last column cut, and
    // the cell at (1, 1) outside and enclosed by inside cells
    const TensorGrid<double, 2> grid(
        {KnotVector<double>(1, {0., 0., .1, .4, .7, 1., 1.}),
         KnotVector<double>(1, {0., 0., .3, .5, 1., 1.})});

    std::vector<CellType> cell_types(12, CellType::inside);

    for (const int element : {3, 7, 11})
        cell_types[element] = CellType::cut;

    cell_types[5] = CellType::outside;

    const Surrogate boundary(grid,
                             iguana::CellClassification<double, 2>(cell_types));
    const Quadrature quadrature(boundary, Gauss(2));

    // Corners of each element of the grid
    std::vector<std::array<double, 2>> starts(12);
    std::vector<std::array<double, 2>> ends(12);

    for (int element = 0; element < grid.num_elements(); ++element) {
        const std::size_t index = static_cast<std::size_t>(element);
        starts[index] = grid.element_start(element);
        ends[index] = grid.element_end(element);
    }

    // Every point lies on the element holding it, the weights of each face
    // add up to its length, and the flux of the position to twice the area
    // of the surrogate domain
    std::vector<double> lengths(
        static_cast<std::size_t>(boundary.num_faces()), 0.);
    double flux = 0.;

    for (int position = 0; position < quadrature.num_elements(); ++position) {
        const std::size_t element =
            static_cast<std::size_t>(quadrature.elements()(position));

        for (int point = quadrature.offsets()(position);
             point < quadrature.offsets()(position + 1); ++point) {
            const double weight = quadrature.weights()(point);

            for (Eigen::Index axis = 0; axis < 2; ++axis) {
                const double coordinate = quadrature.points()(point, axis);
                const std::size_t index = static_cast<std::size_t>(axis);

                REQUIRE(coordinate >= starts[element][index]);
                REQUIRE(coordinate <= ends[element][index]);
            }

            lengths[static_cast<std::size_t>(quadrature.faces()(point))] +=
                weight;
            flux += weight * quadrature.points().row(point).dot(
                                 quadrature.normals().row(point));
        }
    }

    std::size_t index = 0;

    for (int element = 0; element < boundary.num_elements(); ++element) {
        for (const Surrogate::Face& face :
             boundary.faces_on_element(element)) {
            const double length = (face.end[0] - face.start[0])
                                  + (face.end[1] - face.start[1]);

            REQUIRE_THAT(lengths[index++], WithinAbs(length, 1e-14));
        }
    }

    // The domain is [0, .7] x [0, 1] without the hole [.1, .4] x [.3, .5]
    REQUIRE_THAT(flux, WithinAbs(2. * (.7 - .06), 1e-14));
}
