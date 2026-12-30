/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguana/iguana.hpp>

#include <array>
#include <cmath>
#include <stdexcept>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>

namespace
{

using Disk = iguana::MappingDisk<double>;
using Points = iguana::PointMatrix<double, 2>;

/// @brief Points inside the parameter square, off its corners, on a grid
///        of nine by nine
Eigen::MatrixXd inner_points()
{
    Eigen::MatrixXd points(81, 2);

    for (int i = 0; i < 9; ++i) {
        for (int j = 0; j < 9; ++j)
            points.row(9 * i + j) << .05 + .1125 * i, .05 + .1125 * j;
    }

    return points;
}

} // namespace

TEST_CASE("The map of a disk sends the square onto it, differentiates as "
          "its finite differences and inverts its points", "[mapping]")
{
    const Eigen::Vector2d centre(.3, -.2);
    const double radius = 1.5;
    const Disk disk(centre, radius);

    // The sides of the square land on the circle
    const Eigen::VectorXd t = Eigen::VectorXd::LinSpaced(11, 0., 1.);
    Eigen::MatrixXd sides(44, 2);
    sides << Eigen::VectorXd::Zero(11), t, Eigen::VectorXd::Ones(11), t,
        t, Eigen::VectorXd::Zero(11), t, Eigen::VectorXd::Ones(11);
    Points positions;
    disk.positions(sides, positions);

    REQUIRE(((positions.rowwise() - centre.transpose()).rowwise().norm()
             .array() - radius).abs().maxCoeff() < 1e-14);

    // The derivatives against central differences of the map
    const Eigen::MatrixXd points = inner_points();
    std::array<Points, 2> tangents;
    std::array<Points, 3> second_tangents;
    disk.tangents(points, tangents);
    disk.second_tangents(points, second_tangents);

    const double step = 1e-5;

    for (int direction = 0; direction < 2; ++direction) {
        INFO("direction " << direction);
        Eigen::MatrixXd ahead = points;
        Eigen::MatrixXd behind = points;
        ahead.col(direction).array() += step;
        behind.col(direction).array() -= step;

        Points forward;
        Points backward;
        disk.positions(ahead, forward);
        disk.positions(behind, backward);
        const Points tangent = (forward - backward) / (2 * step);

        REQUIRE((tangent - tangents[direction]).cwiseAbs().maxCoeff()
                < 1e-8);

        std::array<Points, 2> forward_tangents;
        std::array<Points, 2> backward_tangents;
        disk.tangents(ahead, forward_tangents);
        disk.tangents(behind, backward_tangents);

        // ξ₁ξ₁ or ξ₂ξ₂ from the tangent along the direction, ξ₁ξ₂ from the
        // other tangent along ξ₁
        const Points pure = (forward_tangents[direction]
                             - backward_tangents[direction]) / (2 * step);

        REQUIRE((pure - second_tangents[direction]).cwiseAbs().maxCoeff()
                < 1e-7);

        if (direction == 0) {
            const Points mixed =
                (forward_tangents[1] - backward_tangents[1]) / (2 * step);

            REQUIRE((mixed - second_tangents[2]).cwiseAbs().maxCoeff()
                    < 1e-7);
        }
    }

    // The inverse brings the points back, and sends a point outside the
    // disk outside the square
    disk.positions(points, positions);
    Points parameters;
    disk.invert(positions, parameters);

    REQUIRE((parameters - points).cwiseAbs().maxCoeff() < 1e-13);

    Points outside(1, 2);
    outside << centre(0) + 2 * radius, centre(1);
    disk.invert(outside, parameters);

    REQUIRE(parameters(0, 0) > 1.);

    REQUIRE_THROWS_AS(Disk(centre, 0.), std::invalid_argument);
}
