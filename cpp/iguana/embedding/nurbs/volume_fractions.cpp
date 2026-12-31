/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "volume_fractions.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "iguana/embedding/embedded_boundary.hpp"
#include "iguana/geometry/mapping_disk.hpp"
#include "iguana/grid/knot_vector.hpp"
#include "iguana/quadrature/gauss_legendre/gauss_legendre.hpp"
#include "iguana/quadrature/quadrature_boundary.hpp"

namespace iguana
{

namespace
{

/**
 * @brief Patch of the finest level of a hierarchical one, the same affine
 *        map on the tensor-product B-splines of that level, whose control
 *        points are its Greville points mapped
 *
 * @pre The map of @p patch is affine
 */
template<std::floating_point T>
Patch<TensorBSpline<T, 2>, 2> finest_patch(
    const Patch<THBSpline<T, 2>, 2>& patch)
{
    const THBSpline<T, 2>& hierarchical = patch.basis();
    const TensorBSpline<T, 2>& basis =
        hierarchical.level(hierarchical.num_levels() - 1);
    const Eigen::VectorX<T> along_x =
        greville_abscissae(basis.axis(0).knots());
    const Eigen::VectorX<T> along_y =
        greville_abscissae(basis.axis(1).knots());

    // Greville points, the first direction running fastest
    PointMatrix<T, 2> points(along_x.size() * along_y.size(), 2);

    for (Eigen::Index row = 0; row < along_y.size(); ++row)
        for (Eigen::Index column = 0; column < along_x.size(); ++column)
            points.row(column + along_x.size() * row) << along_x(column),
                along_y(row);

    PointMatrix<T, 2> coefficients = points * patch.linear_part().transpose();
    coefficients.rowwise() += patch.offset().transpose();

    return {basis, std::move(coefficients)};
}

/// @brief Measure det J of the map of a disk at points of its parameter
///        square, one per row
template<std::floating_point T>
Eigen::VectorX<T> disk_measures(const MappingDisk<T>& disk,
                                const Eigen::MatrixX<T>& points)
{
    std::array<PointMatrix<T, 2>, 2> tangents;
    disk.tangents(points, tangents);

    return tangents[0].col(0).cwiseProduct(tangents[1].col(1))
           - tangents[0].col(1).cwiseProduct(tangents[1].col(0));
}

/**
 * @brief Volume fraction of each cell of the parameter square of the map
 *        of a disk, the part of its physical area inside the domain, from
 *        the points of a quadrature of the boundary pulled back into the
 *        square
 *
 *     α_C = (Σ_q G_C(ξ_q, η_q) n_ξ,q w_q + s |C|) / |C|
 *     G_C(ξ, η) = ∫_{ξ0}^{clamp(ξ, ξ0, ξ1)} det J(σ, η) dσ
 *
 * @details For a cell C = [ξ0, ξ1] x [η0, η1], the field (G_C, 0) has the
 *          measure of the map on C as its divergence over the row of C,
 *          so the divergence theorem gives the physical area of C inside
 *          the domain from the points of the row at or right of C, the
 *          area |C| of the cell in place of its height for an unbounded
 *          domain, s = 1. The integrals of det J take 8-point Gauss rules
 *          along the row and over the cell. With det J constant it is the
 *          fraction an affine map gives
 */
template<std::floating_point T>
Eigen::VectorX<T> disk_fractions(const MappingDisk<T>& disk,
                                 const KnotVector<T>& along_x,
                                 const KnotVector<T>& along_y,
                                 const QuadratureBoundary<T, 2>& quadrature)
{
    const int columns = along_x.num_elements();
    const int num_elements = columns * along_y.num_elements();
    const GaussLegendre<T, 1> rule(8);

    // ∫ det J(σ, η) dσ over [start, end] along the row, at the height η
    const auto along_row = [&disk, &rule](T start, T end, T height) {
        Eigen::MatrixX<T> points(rule.num_points(), 2);
        points.col(0) = start
                        + (end - start) * (rule.points().col(0).array() + 1)
                              / 2;
        points.col(1).setConstant(height);

        return (end - start) / 2
               * rule.weights().dot(disk_measures(disk, points));
    };

    // Points of the boundary in each row, with their cells and the flux
    // n_ξ w of each, and the area the boundary encloses in the square
    struct Point
    {
        int column;
        T xi;
        T eta;
        T flux;
    };

    std::vector<std::vector<Point>> rows(
        static_cast<std::size_t>(along_y.num_elements()));
    std::vector<bool> held(static_cast<std::size_t>(num_elements), false);
    T area = 0;

    for (int entry = 0; entry < quadrature.num_elements(); ++entry) {
        const int cell = quadrature.elements()(entry);
        held[static_cast<std::size_t>(cell)] = true;

        for (int point = quadrature.offsets()(entry);
             point < quadrature.offsets()(entry + 1); ++point) {
            const T xi = quadrature.points()(point, 0);
            const T flux =
                quadrature.weights()(point) * quadrature.normals()(point, 0);

            rows[static_cast<std::size_t>(cell / columns)].push_back(
                {cell % columns, xi, quadrature.points()(point, 1), flux});
            area += xi * flux;
        }
    }

    const T tolerance = EmbeddedBoundary<T, 2>::tolerance;
    const int open = area < 0 ? 1 : 0;
    Eigen::VectorX<T> fractions(num_elements);

    for (int row = 0; row < along_y.num_elements(); ++row) {
        const T bottom = along_y.element_start(row);
        const T top = along_y.element_end(row);

        for (int column = 0; column < columns; ++column) {
            const int cell = column + columns * row;
            const T start = along_x.element_start(column);
            const T end = along_x.element_end(column);

            // The physical area of the cell, from its rows of points
            T measure = 0;

            for (int point = 0; point < rule.num_points(); ++point) {
                const T height =
                    bottom + (top - bottom) * (rule.points()(point, 0) + 1)
                                 / 2;
                measure += (top - bottom) / 2 * rule.weights()(point)
                           * along_row(start, end, height);
            }

            // The flux of (G_C, 0) through the boundary in the row
            T inside = open * measure;

            for (const Point& point :
                 rows[static_cast<std::size_t>(row)]) {
                if (point.column == column)
                    inside += along_row(start, point.xi, point.eta)
                              * point.flux;
                else if (point.column > column)
                    inside += along_row(start, end, point.eta) * point.flux;
            }

            T fraction = std::clamp(inside / measure, T{0}, T{1});

            if (!held[static_cast<std::size_t>(cell)])
                fraction = std::round(fraction);
            else if (fraction < tolerance)
                fraction = 0;
            else if (fraction > 1 - tolerance)
                fraction = 1;

            fractions(cell) = fraction;
        }
    }

    return fractions;
}

} // namespace

template<typename Basis>
    requires (Basis::dimension == 2)
Eigen::VectorX<typename Basis::Scalar> volume_fractions(
    const Patch<Basis, 2>& patch,
    const Boundary<typename Basis::Scalar, 2>& boundary)
{
    using T = typename Basis::Scalar;

    const EmbeddedBoundary<T, 2> embedded(patch, boundary);
    const QuadratureBoundary<T, 2> quadrature(embedded,
                                              GaussLegendre<T, 1>(8));

    const KnotVector<T>& along_x = patch.basis().grid().knots(0);
    const KnotVector<T>& along_y = patch.basis().grid().knots(1);

    // On the map of a disk the fractions weigh its measure, which an affine
    // map keeps constant
    if (embedded.disk())
        return disk_fractions(*embedded.disk(), along_x, along_y,
                              quadrature);
    const int columns = along_x.num_elements();
    const int num_elements = columns * along_y.num_elements();

    // Integrals of (x - x0) n_x ds and n_x ds over the pieces in each cell,
    // and of x n_x ds over all of them, the area the boundary encloses
    Eigen::VectorX<T> first = Eigen::VectorX<T>::Zero(num_elements);
    Eigen::VectorX<T> flux = Eigen::VectorX<T>::Zero(num_elements);
    std::vector<bool> held(static_cast<std::size_t>(num_elements), false);
    T area = 0;

    for (int entry = 0; entry < quadrature.num_elements(); ++entry) {
        const int cell = quadrature.elements()(entry);
        const T start = along_x.element_start(cell % columns);

        held[static_cast<std::size_t>(cell)] = true;

        for (int point = quadrature.offsets()(entry);
             point < quadrature.offsets()(entry + 1); ++point) {
            const T x = quadrature.points()(point, 0);
            const T measure =
                quadrature.weights()(point) * quadrature.normals()(point, 0);

            first(cell) += (x - start) * measure;
            flux(cell) += measure;
            area += x * measure;
        }
    }

    const T tolerance = EmbeddedBoundary<T, 2>::tolerance;
    Eigen::VectorX<T> fractions(num_elements);

    for (int row = 0; row < along_y.num_elements(); ++row) {
        const T height = along_y.element_end(row) - along_y.element_start(row);

        // Flux of the pieces to the right of the cell, and from infinity
        // for an unbounded domain, running leftwards along the row
        T right = area < 0 ? height : T{0};

        for (int column = columns - 1; column >= 0; --column) {
            const int cell = column + columns * row;
            const T width =
                along_x.element_end(column) - along_x.element_start(column);

            T fraction = std::clamp((first(cell) + width * right)
                                        / (width * height),
                                    T{0}, T{1});

            if (!held[static_cast<std::size_t>(cell)])
                fraction = std::round(fraction);
            else if (fraction < tolerance)
                fraction = 0;
            else if (fraction > 1 - tolerance)
                fraction = 1;

            fractions(cell) = fraction;
            right += flux(cell);
        }
    }

    return fractions;
}

template<std::floating_point T>
Eigen::VectorX<T> volume_fractions(const Patch<THBSpline<T, 2>, 2>& patch,
                                   const Boundary<T, 2>& boundary)
{
    if (!patch.is_affine())
        throw std::invalid_argument("volume_fractions: "
                                    "the map of the patch must be affine");

    const HierarchicalGrid<T, 2>& grid = patch.basis().grid();
    const int finest = grid.num_levels() - 1;
    const Eigen::VectorX<T> cells =
        volume_fractions(finest_patch(patch), boundary);

    // Mean over the cells each active element covers, all of equal area
    Eigen::VectorX<T> sums = Eigen::VectorX<T>::Zero(grid.num_elements());
    Eigen::VectorXi counts = Eigen::VectorXi::Zero(grid.num_elements());

    for (int cell = 0; cell < static_cast<int>(cells.size()); ++cell) {
        const int element = element_covering(grid, finest, cell);

        sums(element) += cells(cell);
        ++counts(element);
    }

    return sums.array() / counts.template cast<T>().array();
}

template Eigen::VectorX<double> volume_fractions(
    const Patch<TensorBSpline<double, 2>, 2>&, const Boundary<double, 2>&);
template Eigen::VectorX<double> volume_fractions(
    const Patch<TensorNURBS<double, 2>, 2>&, const Boundary<double, 2>&);
template Eigen::VectorX<double> volume_fractions<double>(
    const Patch<THBSpline<double, 2>, 2>&, const Boundary<double, 2>&);

} // namespace iguana
