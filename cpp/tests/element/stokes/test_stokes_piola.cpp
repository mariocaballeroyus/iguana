/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguana/iguana.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <Eigen/LU>
#include <catch2/catch_test_macros.hpp>

namespace
{

using iguana::CellClassification;
using iguana::CellType;
using iguana::FunctionSpace;
using iguana::PointMatrix;
using Basis = iguana::TensorBSpline<double, 2>;
using Space = iguana::MixedFunctionSpace<Basis>;
using Values = iguana::ElementValues<Basis, 2>;
using Fluid = iguana::StokesElement<Basis, 2>;
using Flow = iguana::NavierStokesElement<Basis, 2>;

/// @brief Uniform open B-splines of a degree on cells of [0, 1]
iguana::BSpline<double> uniform(int degree, int cells)
{
    std::vector<double> knots(degree + 1, 0.);

    for (int cell = 1; cell < cells; ++cell)
        knots.push_back(static_cast<double>(cell) / cells);

    knots.insert(knots.end(), degree + 1, 1.);

    return {degree, knots};
}

/// @brief Bases of the divergence-conforming fields of degree two on cells
///        of the unit square: the two components of the velocity, then the
///        pressure
std::array<Basis, 3> divergence_conforming(int cells)
{
    return {Basis({uniform(3, cells), uniform(2, cells)}),
            Basis({uniform(2, cells), uniform(3, cells)}),
            Basis({uniform(2, cells), uniform(2, cells)})};
}

/// @brief Three points inside an element, off its centre
Eigen::MatrixXd inner_points(const Basis& basis, int element)
{
    const std::array<double, 2> start = basis.grid().element_start(element);
    const std::array<double, 2> end = basis.grid().element_end(element);
    Eigen::MatrixXd points(3, 2);

    for (int point = 0; point < 3; ++point) {
        const double s = .2 + .3 * point;
        const double t = .7 - .25 * point;
        points.row(point) << start[0] + s * (end[0] - start[0]),
            start[1] + t * (end[1] - start[1]);
    }

    return points;
}

/// @brief Random coefficients, one per row of the values
Eigen::VectorXd random_coefficients(Eigen::Index rows, std::mt19937& rng)
{
    std::uniform_real_distribution<double> uniform_value(-1., 1.);
    Eigen::VectorXd coefficients(rows);

    for (Eigen::Index row = 0; row < rows; ++row)
        coefficients(row) = uniform_value(rng);

    return coefficients;
}

} // namespace

TEST_CASE("Element values map the velocity of a Piola space onto the disk",
          "[piola]")
{
    const int cells = 3;
    const std::array<Basis, 3> bases = divergence_conforming(cells);
    const iguana::Patch<Basis, 2> disk(
        bases[2], iguana::MappingDisk<double>({.3, -.2}, 1.5));
    const CellClassification<double, 2> inside(
        std::vector<CellType>(cells * cells, CellType::inside));
    const FunctionSpace<Basis> u_x(bases[0], inside);
    const FunctionSpace<Basis> u_y(bases[1], inside);
    const FunctionSpace<Basis> pressure(bases[2], inside);
    const Space space({u_x, u_y, pressure}, true);

    Values values(disk, space, {.physical_gradients = true});
    std::mt19937 rng(3);
    const double step = 1e-6;

    for (int element = 0; element < cells * cells; ++element) {
        INFO("element " << element);
        const Eigen::MatrixXd points = inner_points(bases[2], element);
        values.reinit(element, points);

        const Eigen::Index rows = values.velocity_values(0).rows();
        const Eigen::VectorXd c = random_coefficients(rows, rng);

        // The divergence of its own formula is the trace of the gradient
        const Eigen::VectorXd divergence =
            values.velocity_divergences().transpose() * c;
        const Eigen::VectorXd trace =
            (values.velocity_gradients(0, 0) + values.velocity_gradients(1, 1))
                .transpose()
            * c;

        REQUIRE((divergence - trace).cwiseAbs().maxCoeff() < 1e-12);

        // The pressure functions are those of the last field over det J
        for (Eigen::Index point = 0; point < points.rows(); ++point) {
            Eigen::Matrix2d jacobian;
            jacobian << values.tangents()[0].row(point).transpose(),
                values.tangents()[1].row(point).transpose();

            REQUIRE((values.pressure_values().col(point)
                     - values.values(2).col(point) / jacobian.determinant())
                        .cwiseAbs().maxCoeff()
                    < 1e-14);
        }

        // The gradients against central differences in physical space
        std::array<std::array<Eigen::VectorXd, 2>, 2> gradient;

        for (std::size_t a = 0; a < 2; ++a) {
            for (std::size_t m = 0; m < 2; ++m)
                gradient[a][m] = values.velocity_gradients(a, m).transpose()
                                 * c;
        }

        PointMatrix<double, 2> positions;
        disk.position_on_element(element, points, positions);

        for (std::size_t m = 0; m < 2; ++m) {
            std::array<Eigen::MatrixXd, 2> moved;

            for (int side = 0; side < 2; ++side) {
                PointMatrix<double, 2> shifted = positions;
                shifted.col(m).array() += side == 0 ? step : -step;
                PointMatrix<double, 2> parameters;
                disk.invert_points(shifted, parameters);
                values.reinit(element, parameters);

                moved[side].resize(2, points.rows());

                for (std::size_t a = 0; a < 2; ++a)
                    moved[side].row(a) =
                        values.velocity_values(a).transpose() * c;
            }

            const Eigen::MatrixXd differences =
                (moved[0] - moved[1]) / (2 * step);

            for (std::size_t a = 0; a < 2; ++a)
                REQUIRE((differences.row(a).transpose() - gradient[a][m])
                            .cwiseAbs().maxCoeff()
                        < 1e-8);
        }
    }
}

TEST_CASE("On an affine patch the Piola Stokes and Galerkin Navier-Stokes "
          "elements are the component-wise ones of scaled coefficients",
          "[piola]")
{
    const double width = 3.;
    const double height = 2.;
    const int cells = 3;
    const std::array<Basis, 3> bases = divergence_conforming(cells);

    // The rectangle, its control points the scaled Greville points
    const Basis& basis = bases[2];
    const Eigen::VectorXd gx =
        iguana::greville_abscissae(basis.axis(0).knots());
    const Eigen::VectorXd gy =
        iguana::greville_abscissae(basis.axis(1).knots());
    PointMatrix<double, 2> net(basis.num_functions(), 2);

    for (Eigen::Index j = 0; j < gy.size(); ++j) {
        for (Eigen::Index i = 0; i < gx.size(); ++i)
            net.row(i + gx.size() * j) << width * gx(i), height * gy(j);
    }

    const iguana::Patch<Basis, 2> patch(basis, net);
    const CellClassification<double, 2> inside(
        std::vector<CellType>(cells * cells, CellType::inside));
    const FunctionSpace<Basis> u_x(bases[0], inside);
    const FunctionSpace<Basis> u_y(bases[1], inside);
    const FunctionSpace<Basis> pressure(bases[2], inside);
    const Space plain({u_x, u_y, pressure});
    const Space piola({u_x, u_y, pressure}, true);

    const iguana::ValueFlags flags{.physical_gradients = true};
    Values by_component(patch, plain, flags);
    Values by_piola(patch, piola, flags);

    const Fluid fluid(1.3);
    const Flow flow(1.3, 3., .4, false);
    const Eigen::VectorXd weights = Eigen::VectorXd::Constant(3, .7);
    Eigen::MatrixXd source(3, 2);
    source << .3, -.4, 1.1, .2, -.5, .9;
    PointMatrix<double, 2> normals(3, 2);
    normals << .6, .8, -1., 0., .28, -.96;

    std::mt19937 rng(7);

    for (int element = 0; element < cells * cells; ++element) {
        INFO("element " << element);
        const Eigen::MatrixXd points = inner_points(basis, element);
        by_component.reinit(element, points);
        by_piola.reinit(element, points);

        // u = T û with T = diag(1 / height, 1 / width), and p = p̂ / det J
        const Eigen::Index rows_x = by_component.values(0).rows();
        const Eigen::Index rows_y = by_component.values(1).rows();
        const Eigen::Index rows_p = by_component.values(2).rows();
        const Eigen::Index rows = rows_x + rows_y + rows_p;
        const auto scaled = [&](const Eigen::VectorXd& c) {
            Eigen::VectorXd mapped = c;
            mapped.segment(0, rows_x) *= height;
            mapped.segment(rows_x, rows_y) *= width;
            mapped.segment(rows_x + rows_y, rows_p) *= width * height;
            return mapped;
        };
        const Eigen::VectorXd c = random_coefficients(rows, rng);
        const Eigen::VectorXd v = random_coefficients(rows, rng);
        const Eigen::VectorXd c_hat = scaled(c);
        const Eigen::VectorXd v_hat = scaled(v);

        // Traces and fluxes give the same fields
        Eigen::MatrixXd a;
        Eigen::MatrixXd b;
        const auto same_field = [&](const iguana::Trace<Basis, 2>& trace) {
            trace.local_trace(by_component, a);
            trace.local_trace(by_piola, b);
            return (a.transpose() * c - b.transpose() * c_hat)
                       .cwiseAbs().maxCoeff()
                   < 1e-13;
        };

        for (std::size_t component = 0; component < 2; ++component) {
            REQUIRE(same_field(Fluid::U(component, false)));

            for (std::size_t direction = 0; direction < 2; ++direction)
                REQUIRE(same_field(Fluid::Gradient(component, direction)));

            const Fluid::T traction(1.3, component);
            traction.local_flux(by_component, normals, a);
            traction.local_flux(by_piola, normals, b);

            REQUIRE((a.transpose() * c - b.transpose() * c_hat)
                        .cwiseAbs().maxCoeff()
                    < 1e-13);
        }

        REQUIRE(same_field(Fluid::P()));
        REQUIRE(same_field(Fluid::Divergence()));

        // The forms are the same bilinear and linear forms of the fields
        Eigen::MatrixXd k;
        Eigen::MatrixXd k_hat;
        Eigen::VectorXd r;
        Eigen::VectorXd r_hat;

        fluid.local_tangent(by_component, weights, source, c, k);
        fluid.local_tangent(by_piola, weights, source, c_hat, k_hat);
        REQUIRE(std::abs(v.dot(k * c) - v_hat.dot(k_hat * c_hat)) < 1e-12);

        fluid.local_mass(by_component, weights, k);
        fluid.local_mass(by_piola, weights, k_hat);
        REQUIRE(std::abs(v.dot(k * c) - v_hat.dot(k_hat * c_hat)) < 1e-12);

        fluid.local_residual(by_component, weights, source, c, r);
        fluid.local_residual(by_piola, weights, source, c_hat, r_hat);
        REQUIRE(std::abs(r.dot(v) - r_hat.dot(v_hat)) < 1e-12);

        flow.local_tangent(by_component, weights, source, c, k);
        flow.local_tangent(by_piola, weights, source, c_hat, k_hat);
        REQUIRE(std::abs(v.dot(k * v) - v_hat.dot(k_hat * v_hat)) < 1e-12);

        flow.local_residual(by_component, weights, source, c, r);
        flow.local_residual(by_piola, weights, source, c_hat, r_hat);
        REQUIRE(std::abs(r.dot(v) - r_hat.dot(v_hat)) < 1e-12);

        // The Piola tangent is the derivative of the Piola residual
        const double step = 1e-6;
        Eigen::VectorXd ahead;
        Eigen::VectorXd behind;
        flow.local_residual(by_piola, weights, source, c_hat + step * v_hat,
                            ahead);
        flow.local_residual(by_piola, weights, source, c_hat - step * v_hat,
                            behind);

        REQUIRE(((ahead - behind) / (2 * step) - k_hat * v_hat)
                    .cwiseAbs().maxCoeff()
                < 1e-7);
    }
}

TEST_CASE("A Piola space needs a scalar field per direction and the "
          "pressure", "[piola]")
{
    const std::array<Basis, 3> bases = divergence_conforming(2);
    const CellClassification<double, 2> inside(
        std::vector<CellType>(4, CellType::inside));
    const FunctionSpace<Basis> u_x(bases[0], inside);
    const FunctionSpace<Basis> u_y(bases[1], inside);
    const FunctionSpace<Basis> vector(bases[2], inside, 2);
    const FunctionSpace<Basis> pressure(bases[2], inside);

    REQUIRE(Space({u_x, u_y, pressure}, true).piola());
    REQUIRE_FALSE(Space({u_x, u_y, pressure}).piola());
    REQUIRE_THROWS_AS(Space({u_x, pressure}, true), std::invalid_argument);
    REQUIRE_THROWS_AS(Space({u_x, vector, pressure}, true),
                      std::invalid_argument);
}
