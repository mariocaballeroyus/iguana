/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "assembler.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "iguana/assembly/element_values.hpp"
#include "iguana/basis/tensor_bspline.hpp"
#include "iguana/basis/tensor_nurbs.hpp"
#include "iguana/basis/thb_spline.hpp"
#include "iguana/condition/neumann_condition.hpp"
#include "iguana/condition/nitsche_condition.hpp"
#include "iguana/condition/penalty_condition.hpp"
#include "iguana/condition/skeleton_nitsche_condition.hpp"
#include "iguana/element/elasticity/elasticity_element.hpp"
#include "iguana/element/navier_stokes/navier_stokes_element.hpp"
#include "iguana/element/navier_stokes/navier_stokes_stabilized_element.hpp"
#include "iguana/element/poisson/poisson_element.hpp"
#include "iguana/element/stokes/grad_div_element.hpp"
#include "iguana/element/stokes/stokes_element.hpp"
#include "iguana/element/stokes/stokes_stabilized_element.hpp"
#include "iguana/grid/knot_vector.hpp"
#include "iguana/utils/multi_index.hpp"

namespace iguana
{

namespace
{

/**
 * @brief Checks the error code of a PETSc call, as this build of PETSc has
 *        no C++ error handler of its own
 *
 * @throws std::runtime_error With the message of PETSc if the call failed
 */
void check_petsc(PetscErrorCode code)
{
    if (code == PETSC_SUCCESS)
        return;

    const char* message = nullptr;
    static_cast<void>(PetscErrorMessage(code, &message, nullptr));

    throw std::runtime_error(std::string("Assembler: ") + message);
}

/**
 * @brief Expands the values at the points of one element or face towards
 *        the boundary they are projected onto, along their distance vectors,
 *        by the Taylor series or by the shift weights of the projection,
 *        about its shift center
 *
 * @param values Values at the points, which are shifted
 * @param projection Projection of the points of a whole quadrature
 * @param first First point of the element or face in @p projection
 * @param count Number of points of the element or face
 * @param order Highest total order of the derivatives
 *
 * @throws std::invalid_argument If the patch is not a B-spline one, whose
 *         basis alone provides the derivatives
 */
template<typename Basis, std::size_t n>
void shift_values(ElementValues<Basis, n>& values,
                  const BoundaryProjection<typename Basis::Scalar>& projection,
                  int first, int count, int order)
{
    using Scalar = typename Basis::Scalar;
    constexpr std::size_t dim = Basis::dimension;

    if constexpr (std::same_as<Basis, TensorBSpline<Scalar, dim>>
                  || std::same_as<Basis, THBSpline<Scalar, dim>>) {
        const Eigen::MatrixX<Scalar> distances =
            projection.distances.middleRows(first, count);

        if (projection.shift_weights.size() == 0) {
            values.shift(distances, order);
        }
        else {
            // The further sets of weights, at the points of the element or
            // face alone
            std::vector<Eigen::MatrixX<Scalar>> coupled;

            for (const Eigen::MatrixX<Scalar>& set
                 : projection.coupled_weights)
                coupled.emplace_back(set.middleRows(first, count));

            values.shift(distances,
                         projection.shift_weights.middleRows(first, count),
                         coupled, order, projection.shift_center);
        }
    }
    else if constexpr (std::same_as<Basis, TensorNURBS<Scalar, dim>>) {
        throw std::invalid_argument("Assembler: "
                                    "a projection needs a B-spline patch");
    }
}

/**
 * @brief Checks that a projection and an order can shift the values at the
 *        points of a quadrature
 *
 * @throws std::invalid_argument If the order is negative, if the
 *         projection does not have one distance vector per point, if it
 *         has shift weights without one row per point and one column per
 *         multi-index of the order, or further weights without shift
 *         weights or of another size
 */
template<std::floating_point T>
void check_projection(const BoundaryProjection<T>& projection, int order,
                      int num_points)
{
    if (order < 0)
        throw std::invalid_argument("Assembler: "
                                    "the order must be non-negative");

    if (projection.distances.rows() != num_points)
        throw std::invalid_argument("Assembler: "
                                    "the projection must have one distance "
                                    "vector per point");

    const Eigen::MatrixX<T>& weights = projection.shift_weights;

    if (weights.size() > 0 && (weights.rows() != num_points
                               || weights.cols() != simplex_size(order)))
        throw std::invalid_argument("Assembler: "
                                    "the shift weights must have one row "
                                    "per point and one column per "
                                    "multi-index of the order");

    for (const Eigen::MatrixX<T>& set : projection.coupled_weights) {
        if (weights.size() == 0 || set.rows() != weights.rows()
            || set.cols() != weights.cols())
            throw std::invalid_argument("Assembler: "
                                        "the coupled weights must have the "
                                        "size of the shift weights");
    }
}

/**
 * @brief Checks that the cell weights of a pass weight every element
 *
 * @throws std::invalid_argument If the cell weights do not have one value
 *         per element
 */
template<std::floating_point T>
void check_cell_weights(const Eigen::VectorX<T>& cell_weights,
                        int num_elements)
{
    if (cell_weights.size() != num_elements)
        throw std::invalid_argument("Assembler: "
                                    "the cell weights must have one value "
                                    "per element");
}

/**
 * @brief Checks the source and the cell weights of an element pass
 *
 * @throws std::invalid_argument If the source does not have one row per
 *         point, or the cell weights one value per element
 */
template<std::floating_point T>
void check_element_data(const Eigen::MatrixX<T>& source,
                        const Eigen::VectorX<T>& cell_weights,
                        int num_points, int num_elements)
{
    if (source.rows() != num_points)
        throw std::invalid_argument("Assembler: "
                                    "the source must have one row per point");

    check_cell_weights(cell_weights, num_elements);
}

/**
 * @brief Checks the data and the projection, if any, of a condition pass
 *
 * @throws std::invalid_argument If the data does not have one value per
 *         point, or as check_projection() does
 */
template<std::floating_point T>
void check_condition_data(const Eigen::VectorX<T>& data,
                          const BoundaryProjection<T>* projection, int order,
                          int num_points)
{
    if (data.size() != num_points)
        throw std::invalid_argument("Assembler: "
                                    "the data must have one value per point");

    if (projection != nullptr)
        check_projection(*projection, order, num_points);
}

/**
 * @brief Checks the faces, the data, the projection, if any, and the cell
 *        weights of a skeleton condition pass
 *
 * @throws std::invalid_argument If the faces are not coupled, or as
 *         check_condition_data() and check_cell_weights() do
 */
template<std::floating_point T>
void check_skeleton_data(bool couple_faces, const Eigen::VectorX<T>& data,
                         const BoundaryProjection<T>* projection, int order,
                         const Eigen::VectorX<T>& cell_weights,
                         int num_points, int num_elements)
{
    // Without the faces coupled, the pattern would grow with each new face
    if (!couple_faces)
        throw std::invalid_argument("Assembler: "
                                    "a skeleton condition needs the faces "
                                    "coupled");

    check_condition_data(data, projection, order, num_points);
    check_cell_weights(cell_weights, num_elements);
}

/**
 * @brief Differentiates the values at the points of one face across it, to
 *        an order
 *
 * @throws std::invalid_argument If the patch is not a B-spline one, whose
 *         basis alone provides the derivatives
 */
template<typename Basis, std::size_t n>
void differentiate_values(ElementValues<Basis, n>& values,
                          std::size_t direction, int order)
{
    using Scalar = typename Basis::Scalar;
    constexpr std::size_t dim = Basis::dimension;

    if constexpr (std::same_as<Basis, TensorBSpline<Scalar, dim>>
                  || std::same_as<Basis, THBSpline<Scalar, dim>>) {
        values.differentiate(direction, order);
    }
    else if constexpr (std::same_as<Basis, TensorNURBS<Scalar, dim>>) {
        throw std::invalid_argument("Assembler: "
                                    "a ghost penalty needs a B-spline patch");
    }
}

/**
 * @brief Replaces the values at the points of one face by a derivative of
 *        orders per field and direction, in physical space
 *
 * @throws std::invalid_argument If the patch is not a B-spline one, whose
 *         basis alone provides the derivatives
 */
template<typename Basis, std::size_t n>
void differentiate_values(
    ElementValues<Basis, n>& values,
    const std::vector<std::array<int, Basis::dimension>>& orders)
{
    using Scalar = typename Basis::Scalar;
    constexpr std::size_t dim = Basis::dimension;

    if constexpr (std::same_as<Basis, TensorBSpline<Scalar, dim>>
                  || std::same_as<Basis, THBSpline<Scalar, dim>>) {
        values.differentiate(orders);
    }
    else if constexpr (std::same_as<Basis, TensorNURBS<Scalar, dim>>) {
        throw std::invalid_argument("Assembler: "
                                    "a ghost penalty needs a B-spline patch");
    }
}

/**
 * @brief Whether every interior knot of a knot vector is simple, so that
 *        its splines have maximal continuity and only their derivatives of
 *        the order of the degree jump between its elements
 */
template<std::floating_point T>
bool simple_interior_knots(const KnotVector<T>& knot_vector)
{
    const std::vector<T>& knots = knot_vector.values();

    for (int element = 1; element < knot_vector.num_elements(); ++element) {
        const T knot = knot_vector.element_start(element);

        if (std::count(knots.begin(), knots.end(), knot) > 1)
            return false;
    }

    return true;
}

/// @brief Whether every interior knot of every direction of a tensor grid
///        is simple
template<std::floating_point T, std::size_t d>
bool simple_interior_knots(const TensorGrid<T, d>& grid)
{
    for (std::size_t direction = 0; direction < d; ++direction) {
        if (!simple_interior_knots(grid.knots(direction)))
            return false;
    }

    return true;
}

/**
 * @brief Whether every interior knot of a hierarchical grid is simple, as
 *        those of its coarsest level are: each level halves the elements
 *        of the one before, which adds simple knots alone
 */
template<std::floating_point T, std::size_t d>
bool simple_interior_knots(const HierarchicalGrid<T, d>& grid)
{
    return simple_interior_knots(grid.level(0));
}

/**
 * @brief Multiplicity r of the knot at which an element starts along a
 *        direction, across which the splines of degree p are C^(p − r)
 */
template<std::floating_point T, std::size_t d>
int start_multiplicity(const TensorGrid<T, d>& grid, int element,
                       std::size_t direction)
{
    const std::vector<T>& knots = grid.knots(direction).values();
    const T knot = grid.element_start(element)[direction];

    return static_cast<int>(std::count(knots.begin(), knots.end(), knot));
}

/**
 * @brief Multiplicity of the knot at which an active element of a
 *        hierarchical grid starts along a direction, that of the coarsest
 *        level: each level halves the elements of the one before, which
 *        adds simple knots alone
 */
template<std::floating_point T, std::size_t d>
int start_multiplicity(const HierarchicalGrid<T, d>& grid, int element,
                       std::size_t direction)
{
    const std::vector<T>& knots = grid.level(0).knots(direction).values();
    const T knot = grid.element_start(element)[direction];

    return std::max(
        static_cast<int>(std::count(knots.begin(), knots.end(), knot)), 1);
}

/**
 * @brief Sums the rows and columns of the local matrix of a face that share
 *        a degree of freedom, those of a function active on both of its
 *        cells, so that PETSc adds each entry once
 *
 * @param local Local matrix, with a row and a column per row of the face
 * @param positions Index of the degree of freedom of each row of the face
 *        among those of the face
 * @param num_dofs Number of degrees of freedom of the face
 * @param folded Output, overwritten, with a row and a column per degree of
 *        freedom of the face
 *
 * @throws std::invalid_argument If @p local does not have a row and a
 *         column per entry of @p positions
 */
template<std::floating_point T>
void fold_face(const Eigen::MatrixX<T>& local,
               const std::vector<int>& positions, std::ptrdiff_t num_dofs,
               Eigen::MatrixX<T>& folded)
{
    const std::ptrdiff_t count = std::ssize(positions);

    // PETSc would otherwise read past the end of a local matrix of another
    // block size, and so would the sums
    if (local.rows() != count || local.cols() != count)
        throw std::invalid_argument("Assembler: "
                                    "the local matrix must match the degrees "
                                    "of freedom of the space");

    folded.setZero(num_dofs, num_dofs);

    for (std::ptrdiff_t col = 0; col < count; ++col) {
        for (std::ptrdiff_t row = 0; row < count; ++row)
            folded(positions[row], positions[col]) += local(row, col);
    }
}

/**
 * @brief Sums the entries of the local residual of a face that share a
 *        degree of freedom, as for a local matrix
 *
 * @throws std::invalid_argument If @p local does not have an entry per
 *         entry of @p positions
 */
template<std::floating_point T>
void fold_face(const Eigen::VectorX<T>& local,
               const std::vector<int>& positions, std::ptrdiff_t num_dofs,
               Eigen::VectorX<T>& folded)
{
    const std::ptrdiff_t count = std::ssize(positions);

    if (local.size() != count)
        throw std::invalid_argument("Assembler: "
                                    "the local residual must match the "
                                    "degrees of freedom of the space");

    folded.setZero(num_dofs);

    for (std::ptrdiff_t row = 0; row < count; ++row)
        folded(positions[row]) += local(row);
}

/**
 * @brief Sums the columns of a local matrix of a face that share a degree
 *        of freedom, as for its rows and columns, its rows those of the
 *        multipliers read on the face
 *
 * @throws std::invalid_argument If @p local does not have a column per
 *         entry of @p positions
 */
template<std::floating_point T>
void fold_columns(const Eigen::MatrixX<T>& local,
                  const std::vector<int>& positions, std::ptrdiff_t num_dofs,
                  Eigen::MatrixX<T>& folded)
{
    const std::ptrdiff_t count = std::ssize(positions);

    if (local.cols() != count)
        throw std::invalid_argument("Assembler: "
                                    "the local matrix must match the degrees "
                                    "of freedom of the space");

    folded.setZero(local.rows(), num_dofs);

    for (std::ptrdiff_t col = 0; col < count; ++col)
        folded.col(positions[col]) += local.col(col);
}

/**
 * @brief Cells around each element of a grid: the element itself and, with
 *        the faces coupled, the elements across each of its interior faces
 *
 * @param grid Grid, a tensor or a hierarchical one, whose interior faces
 *        pair the neighbours
 * @param couple_faces Whether to add the neighbours across the faces
 * @return The cells around each element, the element itself first
 */
template<typename Grid>
std::vector<std::vector<int>> cells_around(const Grid& grid,
                                           bool couple_faces)
{
    std::vector<std::vector<int>> cells(
        static_cast<std::size_t>(grid.num_elements()));

    for (std::size_t element = 0; element < cells.size(); ++element)
        cells[element].assign(1, static_cast<int>(element));

    if (!couple_faces)
        return cells;

    for (int face = 0; face < grid.num_faces(); ++face) {
        const std::array<int, 2> elements = grid.face_elements(face);
        cells[static_cast<std::size_t>(elements[0])].push_back(elements[1]);
        cells[static_cast<std::size_t>(elements[1])].push_back(elements[0]);
    }

    return cells;
}

/**
 * @brief Compressed rows of the sparsity pattern of a space on the grid of
 *        a patch: an entry for every pair of degrees of freedom sharing an
 *        element and, with the faces coupled, for every pair on the two
 *        cells of an interior face
 *
 * Each row takes the degrees of freedom of the cells around its elements
 * once, skipping those it already holds, so that building the pattern
 * takes the memory of the pattern itself
 *
 * @param space Space whose degrees of freedom number the rows and columns
 * @param patch Patch whose grid the elements of the space must be
 * @param couple_faces Whether to pair the two cells of every interior face
 * @param offsets Output, the first entry of each row, followed by the
 *        number of entries
 * @param columns Output, the columns of each row in increasing order
 *
 * @throws std::invalid_argument If the space does not have the elements of
 *         the patch
 */
template<typename Basis, std::size_t n>
void sparsity_pattern(const MixedFunctionSpace<Basis>& space,
                      const Patch<Basis, n>& patch, bool couple_faces,
                      std::vector<PetscInt>& offsets,
                      std::vector<PetscInt>& columns)
{
    // The values locate the points of each element in every basis, checked
    // before the system exists, as nothing would destroy it. The fields
    // share the elements of the first
    if (!same_elements(space.field(0).basis().grid(),
                       patch.basis().grid()))
        throw std::invalid_argument("Assembler: "
                                    "the space must have the elements of the "
                                    "patch");

    // The neighbours across the faces of the grid, of every level on a
    // hierarchical one
    const std::vector<std::vector<int>> neighbourhoods =
        cells_around(patch.basis().grid(), couple_faces);

    const int num_elements = space.num_elements();
    const int num_dofs = space.num_dofs();

    // The degrees of freedom of each element, and the elements of each
    // degree of freedom, outside cells listing none
    std::vector<std::vector<int>> element_dofs(num_elements);
    std::vector<std::vector<int>> dof_elements(num_dofs);

    for (int element = 0; element < num_elements; ++element) {
        space.dofs_on_element(element, element_dofs[element]);

        for (const int dof : element_dofs[element])
            dof_elements[dof].push_back(element);
    }

    // The last row that took each column, which marks the columns a row
    // already holds without clearing anything between rows
    std::vector<int> last_row(num_dofs, -1);
    offsets.assign(1, 0);
    columns.clear();

    for (int row = 0; row < num_dofs; ++row) {
        for (const int element : dof_elements[row]) {
            for (const int cell : neighbourhoods[element]) {
                for (const int col : element_dofs[cell]) {
                    if (last_row[col] == row)
                        continue;

                    last_row[col] = row;
                    columns.push_back(col);
                }
            }
        }

        std::sort(columns.begin() + offsets.back(), columns.end());
        offsets.push_back(static_cast<PetscInt>(columns.size()));
    }
}

/**
 * @brief Adds the multipliers of conditions to the compressed rows of the
 *        sparsity pattern of a space, in rows and columns after its degrees
 *        of freedom
 *
 * Each multiplier pairs with the degrees of freedom of the cells where it
 * is active, those of both cells of every face where it is read for a
 * skeleton condition, both ways, and with itself, so that its row has a
 * diagonal. The multipliers of a loop of a skeleton condition pair with
 * each other instead, for the row that ties them to the pressure, and so
 * do those read on one face of a stabilized one, for its stabilization
 *
 * @param space Space whose degrees of freedom number the rows of the
 *        pattern
 * @param multipliers Conditions whose multipliers follow the degrees of
 *        freedom, in order
 * @param skeleton_multipliers Skeleton conditions whose multipliers follow
 *        those of @p multipliers, in order
 * @param offsets The first entry of each row, followed by the number of
 *        entries, extended with the rows of the multipliers
 * @param columns The columns of each row in increasing order, extended
 *
 * @pre The quadrature of every condition holds cells of the space
 */
template<typename Basis, std::size_t n>
void add_multipliers(
    const MixedFunctionSpace<Basis>& space,
    const std::vector<std::reference_wrapper<
        const LagrangeMultiplierCondition<Basis, n>>>& multipliers,
    const std::vector<std::reference_wrapper<
        const SkeletonMultiplierCondition<Basis, n>>>& skeleton_multipliers,
    std::vector<PetscInt>& offsets, std::vector<PetscInt>& columns)
{
    const int num_dofs = space.num_dofs();

    // The degrees of freedom of the cells where each multiplier is active,
    // condition after condition, and the multipliers it pairs with
    std::vector<std::vector<int>> multiplier_dofs;
    std::vector<std::vector<int>> multiplier_pairs;
    std::vector<int> active;
    std::vector<int> dofs;

    for (const LagrangeMultiplierCondition<Basis, n>& condition :
         multipliers) {
        const QuadratureBoundary<typename Basis::Scalar, Basis::dimension>&
            quadrature = condition.quadrature();
        const std::size_t first = multiplier_dofs.size();
        multiplier_dofs.resize(first + condition.num_multipliers());

        for (int held = 0; held < quadrature.num_elements(); ++held) {
            const int first_point = quadrature.offsets()(held);
            const int count = quadrature.offsets()(held + 1) - first_point;
            condition.active_on(first_point, count, active);
            space.dofs_on_element(quadrature.elements()(held), dofs);

            for (const int multiplier : active) {
                std::vector<int>& coupled = multiplier_dofs[first + multiplier];
                coupled.insert(coupled.end(), dofs.begin(), dofs.end());
            }
        }
    }

    for (const SkeletonMultiplierCondition<Basis, n>& condition :
         skeleton_multipliers) {
        const QuadratureSkeleton<typename Basis::Scalar, Basis::dimension>&
            quadrature = condition.quadrature();
        const std::size_t first = multiplier_dofs.size();
        multiplier_dofs.resize(first + condition.num_multipliers());
        multiplier_pairs.resize(multiplier_dofs.size());

        for (const std::vector<int>& loop : condition.loops()) {
            for (const int multiplier : loop) {
                std::vector<int>& paired = multiplier_pairs[first + multiplier];

                for (const int other : loop)
                    paired.push_back(static_cast<int>(first) + other);
            }
        }

        for (int face = 0; face < quadrature.num_faces(); ++face) {
            const int first_point = quadrature.offsets()(face);
            const int count = quadrature.offsets()(face + 1) - first_point;
            condition.active_on(first_point, count, active);

            for (const int side : {0, 1}) {
                space.dofs_on_element(quadrature.cells()(face, side), dofs);

                for (const int multiplier : active) {
                    std::vector<int>& coupled =
                        multiplier_dofs[first + multiplier];
                    coupled.insert(coupled.end(), dofs.begin(), dofs.end());
                }
            }

            if (condition.stabilization() > 0) {
                for (const int multiplier : active) {
                    std::vector<int>& paired =
                        multiplier_pairs[first + multiplier];

                    for (const int other : active)
                        paired.push_back(static_cast<int>(first) + other);
                }
            }
        }
    }

    // Each degree of freedom once, in increasing order, and the multipliers
    // of each degree of freedom, in increasing order too
    std::vector<std::vector<int>> dof_multipliers(num_dofs);

    for (std::size_t multiplier = 0; multiplier < multiplier_dofs.size();
         ++multiplier) {
        std::vector<int>& coupled = multiplier_dofs[multiplier];
        std::ranges::sort(coupled);
        coupled.erase(std::unique(coupled.begin(), coupled.end()),
                      coupled.end());

        for (const int dof : coupled)
            dof_multipliers[dof].push_back(num_dofs
                                           + static_cast<int>(multiplier));
    }

    // The rows of the space gain the columns of their multipliers, which
    // follow every degree of freedom, and each multiplier takes a row of its
    // degrees of freedom and its diagonal
    std::vector<PetscInt> extended_offsets{0};
    std::vector<PetscInt> extended_columns;

    for (int row = 0; row < num_dofs; ++row) {
        extended_columns.insert(extended_columns.end(),
                                columns.begin() + offsets[row],
                                columns.begin() + offsets[row + 1]);
        extended_columns.insert(extended_columns.end(),
                                dof_multipliers[row].begin(),
                                dof_multipliers[row].end());
        extended_offsets.push_back(
            static_cast<PetscInt>(extended_columns.size()));
    }

    multiplier_pairs.resize(multiplier_dofs.size());

    for (std::size_t multiplier = 0; multiplier < multiplier_dofs.size();
         ++multiplier) {
        extended_columns.insert(extended_columns.end(),
                                multiplier_dofs[multiplier].begin(),
                                multiplier_dofs[multiplier].end());

        // Its loop and those read with it, each once, increasing and
        // itself included, or its diagonal alone
        std::vector<int>& paired = multiplier_pairs[multiplier];
        std::ranges::sort(paired);
        paired.erase(std::ranges::unique(paired).begin(), paired.end());

        if (paired.empty())
            extended_columns.push_back(num_dofs
                                       + static_cast<int>(multiplier));

        for (const int other : paired)
            extended_columns.push_back(num_dofs + other);

        extended_offsets.push_back(
            static_cast<PetscInt>(extended_columns.size()));
    }

    offsets = std::move(extended_offsets);
    columns = std::move(extended_columns);
}

/**
 * @brief Visits the cells of a domain quadrature whose weight is not zero,
 *        with the values at their points and the physical weights there
 *
 * @details The physical weights are the quadrature weights times the
 *          measure, times the weight of the test functions of the cell,
 *          constant on it
 *
 * @param visit Called with the cell, the first of its points and their
 *        number, the values and the weights
 */
template<typename Basis, std::size_t n, typename Visit>
void visit_cells(
    const Patch<Basis, n>& patch, const MixedFunctionSpace<Basis>& space,
    ValueFlags flags,
    const QuadratureDomain<typename Basis::Scalar, Basis::dimension>&
        quadrature,
    const Eigen::VectorX<typename Basis::Scalar>& cell_weights, Visit&& visit)
{
    using Scalar = typename Basis::Scalar;

    ElementValues<Basis, n> values(patch, space, flags);
    Eigen::MatrixX<Scalar> points;
    Eigen::VectorX<Scalar> weights;

    for (int held = 0; held < quadrature.num_elements(); ++held) {
        const int cell = quadrature.elements()(held);
        const Scalar cell_weight = cell_weights(cell);

        // A cell of weight zero adds nothing
        if (cell_weight == 0)
            continue;

        const int first = quadrature.offsets()(held);
        const int count = quadrature.offsets()(held + 1) - first;

        points = quadrature.points().middleRows(first, count);
        values.reinit(cell, points);

        // Physical weights, the quadrature weights times the measure, times
        // the weight of the test functions of the cell, constant on it
        weights = quadrature.weights().segment(first, count);
        weights = cell_weight * weights.cwiseProduct(values.measures());

        visit(cell, first, count, values, weights);
    }
}

/**
 * @brief Checks that a projection, if any, may shift the values of a space
 *
 * @throws std::invalid_argument If the projection would shift the values of
 *         a space whose velocity Piola maps by a series rewritten with an
 *         equation, whose terms would need the derivatives of the map
 */
template<typename Basis>
void check_shift(const MixedFunctionSpace<Basis>& space,
                 const BoundaryProjection<typename Basis::Scalar>* projection)
{
    if (projection != nullptr && space.piola()
        && projection->shift_weights.size() > 0)
        throw std::invalid_argument("Assembler: "
                                    "a shift rewritten with an equation "
                                    "needs a velocity mapped component-wise");
}

/**
 * @brief Visits the cells of a boundary quadrature, with the values at
 *        their points, expanded along a projection when one is given, and
 *        the boundary weights and physical normals there
 *
 * @param visit Called with the cell, the first of its points and their
 *        number, the values, the shifted values, the weights and the
 *        normals
 */
template<typename Basis, std::size_t n, typename Visit>
void visit_boundary_cells(
    const Patch<Basis, n>& patch, const MixedFunctionSpace<Basis>& space,
    ValueFlags flags,
    const QuadratureBoundary<typename Basis::Scalar, Basis::dimension>&
        quadrature,
    const BoundaryProjection<typename Basis::Scalar>* projection, int order,
    Visit&& visit)
{
    using Scalar = typename Basis::Scalar;

    check_shift(space, projection);

    ElementValues<Basis, n> values(patch, space, flags);
    ElementValues<Basis, n> shifted_values(patch, space, flags);
    Eigen::MatrixX<Scalar> points;
    Eigen::MatrixX<Scalar> normals;
    Eigen::VectorX<Scalar> measures;
    Eigen::VectorX<Scalar> weights;
    PointMatrix<Scalar, n> physical_normals;

    for (int held = 0; held < quadrature.num_elements(); ++held) {
        const int cell = quadrature.elements()(held);
        const int first = quadrature.offsets()(held);
        const int count = quadrature.offsets()(held + 1) - first;

        points = quadrature.points().middleRows(first, count);
        values.reinit(cell, points);

        // With a projection, the values are also expanded towards the
        // boundary along the distance vectors, the weights and normals
        // staying those of the points. Otherwise the shifted values are the
        // values themselves
        if (projection != nullptr) {
            shifted_values.reinit(cell, points);
            shift_values(shifted_values, *projection, first, count, order);
        }

        const ElementValues<Basis, n>& shifted =
            projection != nullptr ? shifted_values : values;

        // Boundary weights, the quadrature weights times the measure of the
        // boundary through the map, and the normals in physical space, from
        // the normals in parameter space
        normals = quadrature.normals().middleRows(first, count);
        Patch<Basis, n>::boundary_measure_on_element(values.tangents(),
                                                     normals, measures);
        Patch<Basis, n>::physical_normal_on_element(values.tangents(),
                                                    normals,
                                                    physical_normals);
        weights = quadrature.weights().segment(first, count);
        weights = weights.cwiseProduct(measures);

        visit(cell, first, count, values, shifted, weights, physical_normals);
    }
}

/**
 * @brief Visits the faces of a skeleton quadrature across which the
 *        weights of the cells jump, with the values of each cell at their
 *        points, expanded along a projection when one is given, and the
 *        face weights and physical normals there
 *
 * @param visit Called with the cells before and after the face, the first
 *        of its points and their number, the values of each cell, their
 *        shifted values, the weights of the two cells, the face weights and
 *        the normals
 */
template<typename Basis, std::size_t n, typename Visit>
void visit_jump_faces(
    const Patch<Basis, n>& patch, const MixedFunctionSpace<Basis>& space,
    ValueFlags flags,
    const QuadratureSkeleton<typename Basis::Scalar, Basis::dimension>&
        quadrature,
    const BoundaryProjection<typename Basis::Scalar>* projection, int order,
    const Eigen::VectorX<typename Basis::Scalar>& cell_weights, Visit&& visit)
{
    using Scalar = typename Basis::Scalar;

    check_shift(space, projection);

    ElementValues<Basis, n> before(patch, space, flags);
    ElementValues<Basis, n> after(patch, space, flags);
    ElementValues<Basis, n> shifted_before(patch, space, flags);
    ElementValues<Basis, n> shifted_after(patch, space, flags);
    Eigen::MatrixX<Scalar> points;
    Eigen::MatrixX<Scalar> normals;
    Eigen::VectorX<Scalar> measures;
    Eigen::VectorX<Scalar> weights;
    PointMatrix<Scalar, n> physical_normals;

    for (int face = 0; face < quadrature.num_faces(); ++face) {
        const int cell_before = quadrature.cells()(face, 0);
        const int cell_after = quadrature.cells()(face, 1);
        const std::array<Scalar, 2> side_weights{cell_weights(cell_before),
                                                 cell_weights(cell_after)};

        // Without a jump of the test functions, the condition adds nothing
        if (side_weights[0] == side_weights[1])
            continue;

        const int first = quadrature.offsets()(face);
        const int count = quadrature.offsets()(face + 1) - first;

        // The values of each cell, with its own polynomial, at the same
        // points, and with a projection also expanded towards the boundary
        // along the same distance vectors
        points = quadrature.points().middleRows(first, count);
        before.reinit(cell_before, points);
        after.reinit(cell_after, points);

        if (projection != nullptr) {
            shifted_before.reinit(cell_before, points);
            shifted_after.reinit(cell_after, points);
            shift_values(shifted_before, *projection, first, count, order);
            shift_values(shifted_after, *projection, first, count, order);
        }

        const bool shifted = projection != nullptr;

        // Face weights and physical normals through the map, which is
        // continuous across the face, from the cell before to the cell after
        normals = quadrature.normals().middleRows(first, count);
        Patch<Basis, n>::boundary_measure_on_element(before.tangents(),
                                                     normals, measures);
        Patch<Basis, n>::physical_normal_on_element(before.tangents(),
                                                    normals,
                                                    physical_normals);
        weights = quadrature.weights().segment(first, count);
        weights = weights.cwiseProduct(measures);

        visit(cell_before, cell_after, first, count, before, after,
              shifted ? shifted_before : before,
              shifted ? shifted_after : after, side_weights, weights,
              physical_normals);
    }
}

/**
 * @brief Visits the faces of a skeleton quadrature once per order of the
 *        derivatives of some bases that jump across each, with the values
 *        of each cell at their points differentiated across the face to
 *        that order, and the face weights
 *
 * Across a knot of multiplicity r of a basis of degree p there, the orders
 * p − r + 1 to p jump, the values too past r = p. The face is visited for
 * those of every basis
 *
 * @param bases Bases whose degrees and knots give the orders
 * @param visit Called with the cells before and after the face, the values
 *        of each, the weights and the order
 */
template<typename Basis, std::size_t n, typename Visit>
void visit_ghost_faces(
    const Patch<Basis, n>& patch, const MixedFunctionSpace<Basis>& space,
    ValueFlags flags,
    const QuadratureSkeleton<typename Basis::Scalar, Basis::dimension>&
        quadrature,
    const std::vector<std::reference_wrapper<const Basis>>& bases,
    Visit&& visit)
{
    using Scalar = typename Basis::Scalar;

    ElementValues<Basis, n> before(patch, space, flags);
    ElementValues<Basis, n> after(patch, space, flags);
    Eigen::MatrixX<Scalar> points;
    Eigen::MatrixX<Scalar> normals;
    Eigen::VectorX<Scalar> measures;
    Eigen::VectorX<Scalar> weights;

    for (int face = 0; face < quadrature.num_faces(); ++face) {
        const int first = quadrature.offsets()(face);
        const int count = quadrature.offsets()(face + 1) - first;
        const int cell_before = quadrature.cells()(face, 0);
        const int cell_after = quadrature.cells()(face, 1);
        const std::size_t direction =
            static_cast<std::size_t>(quadrature.directions()(face));

        // The orders of every basis across the knot of the face, at which
        // the cell after it starts
        int lowest = std::numeric_limits<int>::max();
        int highest = 0;

        for (const Basis& basis : bases) {
            const int degree = basis.degrees()[direction];
            const int multiplicity =
                start_multiplicity(basis.grid(), cell_after, direction);
            lowest = std::min(lowest, std::max(degree - multiplicity + 1, 0));
            highest = std::max(highest, degree);
        }

        points = quadrature.points().middleRows(first, count);
        before.reinit(cell_before, points);
        after.reinit(cell_after, points);

        // Face weights, the quadrature weights times the measure of the face
        // through the map, which is continuous across it
        normals = quadrature.normals().middleRows(first, count);
        Patch<Basis, n>::boundary_measure_on_element(before.tangents(),
                                                     normals, measures);
        weights = quadrature.weights().segment(first, count);
        weights = weights.cwiseProduct(measures);

        // The values of each cell, with its own polynomial, differentiated
        // across the face at the same points
        for (int order = lowest; order <= highest; ++order) {
            differentiate_values(before, direction, order);
            differentiate_values(after, direction, order);
            visit(cell_before, cell_after, before, after, weights, order);
        }
    }
}

/**
 * @brief Visits the faces of a skeleton quadrature with the values of both
 *        of their cells derived as a mixed ghost penalty reads them, and
 *        the face weights
 *
 * @param pressure Basis of the pressure, whose degree across each face is
 *        the order of the derivatives
 * @param visit Called with the cells before and after the face, the values
 *        of each, the weights and the degree k of the pressure across it
 */
template<typename Basis, std::size_t n, typename Visit>
void visit_mixed_ghost_faces(
    const Patch<Basis, n>& patch, const MixedFunctionSpace<Basis>& space,
    ValueFlags flags,
    const QuadratureSkeleton<typename Basis::Scalar, Basis::dimension>&
        quadrature,
    const Basis& pressure, Visit&& visit)
{
    using Scalar = typename Basis::Scalar;
    constexpr std::size_t dim = Basis::dimension;

    ElementValues<Basis, n> before(patch, space, flags);
    ElementValues<Basis, n> after(patch, space, flags);
    Eigen::MatrixX<Scalar> points;
    Eigen::MatrixX<Scalar> normals;
    Eigen::VectorX<Scalar> measures;
    Eigen::VectorX<Scalar> weights;
    std::vector<std::array<int, dim>> orders(n + 1);

    for (int face = 0; face < quadrature.num_faces(); ++face) {
        const int first = quadrature.offsets()(face);
        const int count = quadrature.offsets()(face + 1) - first;
        const int cell_before = quadrature.cells()(face, 0);
        const int cell_after = quadrature.cells()(face, 1);
        const std::size_t direction =
            static_cast<std::size_t>(quadrature.directions()(face));
        const int degree = pressure.degrees()[direction];

        points = quadrature.points().middleRows(first, count);
        before.reinit(cell_before, points);
        after.reinit(cell_after, points);

        // A velocity mapped by Piola derives its divergence and its pressure
        // with the fields across the face. Otherwise ∂ₙᵏ ∂_c u_c of each
        // component c, its term of ∂ₙᵏ div u, then ∂ₙᵏ p
        if (space.piola()) {
            differentiate_values(before, direction, degree);
            differentiate_values(after, direction, degree);
        }
        else {
            for (std::size_t field = 0; field <= n; ++field) {
                orders[field].fill(0);
                orders[field][direction] = degree;

                if (field < n)
                    ++orders[field][field];
            }

            differentiate_values(before, orders);
            differentiate_values(after, orders);
        }

        // Face weights, the quadrature weights times the measure of the face
        // through the map, which is continuous across it
        normals = quadrature.normals().middleRows(first, count);
        Patch<Basis, n>::boundary_measure_on_element(before.tangents(),
                                                     normals, measures);
        weights = quadrature.weights().segment(first, count);
        weights = weights.cwiseProduct(measures);

        visit(cell_before, cell_after, before, after, weights, degree);
    }
}

/**
 * @brief Visits the faces of a skeleton quadrature with the values of both
 *        of their cells at the points a domain quadrature holds on each,
 *        every cell with its own polynomial, extended into the other, and
 *        the volume weights of each cell
 *
 * @param visit Called with the cells before and after the face, the values
 *        of the cell before and of the cell after at the points of the cell
 *        before, those of the cell before and of the cell after at the
 *        points of the cell after, and the weights of each cell
 *
 * @throws std::invalid_argument If a cell of a face holds no points of the
 *         domain quadrature
 */
template<typename Basis, std::size_t n, typename Visit>
void visit_ghost_patches(
    const Patch<Basis, n>& patch, const MixedFunctionSpace<Basis>& space,
    ValueFlags flags,
    const QuadratureSkeleton<typename Basis::Scalar, Basis::dimension>& faces,
    const QuadratureDomain<typename Basis::Scalar, Basis::dimension>& cells,
    Visit&& visit)
{
    using Scalar = typename Basis::Scalar;

    // The position of each cell among those the domain quadrature holds,
    // -1 for none
    std::vector<int> held(static_cast<std::size_t>(space.num_elements()), -1);

    for (int index = 0; index < cells.num_elements(); ++index)
        held[static_cast<std::size_t>(cells.elements()(index))] = index;

    ElementValues<Basis, n> before(patch, space, flags);
    ElementValues<Basis, n> after_in_before(patch, space, flags);
    ElementValues<Basis, n> before_in_after(patch, space, flags);
    ElementValues<Basis, n> after(patch, space, flags);
    Eigen::MatrixX<Scalar> points;
    Eigen::VectorX<Scalar> weights_before;
    Eigen::VectorX<Scalar> weights_after;

    // The points and weights the domain quadrature holds on a cell
    const auto rule = [&cells, &held](int cell, Eigen::MatrixX<Scalar>& at,
                                      Eigen::VectorX<Scalar>& weights) {
        const int index = held[static_cast<std::size_t>(cell)];

        if (index < 0)
            throw std::invalid_argument("Assembler: "
                                        "a volume ghost penalty needs points "
                                        "on the cells of its faces");

        const int first = cells.offsets()(index);
        const int count = cells.offsets()(index + 1) - first;
        at = cells.points().middleRows(first, count);
        weights = cells.weights().segment(first, count);
    };

    for (int face = 0; face < faces.num_faces(); ++face) {
        const int cell_before = faces.cells()(face, 0);
        const int cell_after = faces.cells()(face, 1);

        // At the points of each cell, its own values and those of the other
        // cell, whose polynomial an evaluation on it extends, and the volume
        // weights of the cell through the map
        rule(cell_before, points, weights_before);
        before.reinit(cell_before, points);
        after_in_before.reinit(cell_after, points);
        weights_before = weights_before.cwiseProduct(before.measures());

        rule(cell_after, points, weights_after);
        before_in_after.reinit(cell_before, points);
        after.reinit(cell_after, points);
        weights_after = weights_after.cwiseProduct(after.measures());

        visit(cell_before, cell_after, before, after_in_before,
              before_in_after, after, weights_before, weights_after);
    }
}

/**
 * @brief Whether every coefficient is zero, as when a linear problem
 *        assembles its load
 */
bool all_zero(Vec coefficients)
{
    PetscReal largest = 0;
    check_petsc(VecNorm(coefficients, NORM_INFINITY, &largest));

    return largest == 0;
}

/**
 * @brief Read access to the entries of a PETSc vector for the length of a
 *        pass, given back even when the pass throws
 */
class Entries
{
public:
    explicit Entries(Vec vector) : vector_(vector)
    {
        check_petsc(VecGetArrayRead(vector_, &entries_));
    }

    ~Entries()
    {
        // A destructor must not throw, so a failure is left to PETSc to
        // report
        static_cast<void>(VecRestoreArrayRead(vector_, &entries_));
    }

    Entries(const Entries&) = delete;
    Entries& operator=(const Entries&) = delete;

    /// @brief The entries at degrees of freedom, one per row
    template<std::floating_point T>
    void gather(std::span<const int> dofs, Eigen::VectorX<T>& local) const
    {
        local.resize(std::ssize(dofs));

        for (std::ptrdiff_t row = 0; row < local.size(); ++row)
            local(row) = entries_[dofs[row]];
    }

    /// @brief The entries at the degrees of freedom of the rows of a face,
    ///        given by their positions among the degrees of freedom
    template<std::floating_point T>
    void gather(std::span<const int> dofs, std::span<const int> positions,
                Eigen::VectorX<T>& local) const
    {
        local.resize(std::ssize(positions));

        for (std::ptrdiff_t row = 0; row < local.size(); ++row)
            local(row) = entries_[dofs[positions[row]]];
    }

private:
    /// @brief Vector whose entries are read
    Vec vector_;

    /// @brief Its entries, while they are read
    const PetscScalar* entries_ = nullptr;
};

/**
 * @brief Bases of the fields a ghost penalty extends, checked to suit it:
 *        that of its field, or every velocity field for the velocity of a
 *        space whose velocity Piola maps, which mixes them
 *
 * @throws std::invalid_argument If the faces are not coupled, if the map of
 *         the patch is neither affine nor in closed form, or if the field of
 *         the penalty is not one of the space
 */
template<typename Basis, std::size_t n>
std::vector<std::reference_wrapper<const Basis>> ghost_bases(
    bool couple_faces, const Patch<Basis, n>& patch,
    const MixedFunctionSpace<Basis>& space,
    const SkeletonGhostPenalty<Basis, n>& penalty)
{
    // Without the faces coupled, the pattern would grow with each new face
    if (!couple_faces)
        throw std::invalid_argument("Assembler: "
                                    "a ghost penalty needs the faces coupled");

    // Only where the map is smooth across the knot lines, as an affine one
    // or one in closed form, do the jumps of the derivatives across them
    // give those of the physical normal derivatives
    if (!patch.is_affine() && patch.has_control_points())
        throw std::invalid_argument("Assembler: "
                                    "a ghost penalty needs an affine patch "
                                    "or a map in closed form");

    // The bases give the degrees and the multiplicities of the knots
    const std::size_t field = penalty.field(space.num_fields());

    if (field >= space.num_fields())
        throw std::invalid_argument("Assembler: "
                                    "a ghost penalty must act on a field of "
                                    "the space");

    std::vector<std::reference_wrapper<const Basis>> bases;

    if (space.piola() && field < n) {
        for (std::size_t component = 0; component < n; ++component)
            bases.emplace_back(space.field(component).basis());
    }
    else {
        bases.emplace_back(space.field(field).basis());
    }

    return bases;
}

/**
 * @brief Checks that a volume ghost penalty suits the assembly
 *
 * @throws std::invalid_argument If the faces are not coupled, if the space
 *         maps its velocity by Piola on a map neither affine nor in closed
 *         form, or if the field of the penalty is not one of the space
 */
template<typename Basis, std::size_t n>
void check_volume_ghost(bool couple_faces, const Patch<Basis, n>& patch,
                        const MixedFunctionSpace<Basis>& space,
                        const VolumeGhostPenalty<Basis, n>& penalty)
{
    // Without the faces coupled, the pattern would grow with each new face
    if (!couple_faces)
        throw std::invalid_argument("Assembler: "
                                    "a ghost penalty needs the faces coupled");

    // A velocity mapped by Piola extends a cell into the other with the map
    // there, which the polynomial of the cell gives only on an affine map
    if (space.piola() && !patch.is_affine() && patch.has_control_points())
        throw std::invalid_argument("Assembler: "
                                    "a ghost penalty on a velocity mapped by "
                                    "Piola needs an affine patch or a map in "
                                    "closed form");

    if (penalty.field(space.num_fields()) >= space.num_fields())
        throw std::invalid_argument("Assembler: "
                                    "a ghost penalty must act on a field of "
                                    "the space");
}

/**
 * @brief Basis of the pressure of a mixed ghost penalty, checked to suit the
 *        assembly
 *
 * @throws std::invalid_argument As Assembler::assemble_tangent() documents
 *         for a mixed ghost penalty
 */
template<typename Basis, std::size_t n>
const Basis& mixed_ghost_basis(bool couple_faces,
                               const Patch<Basis, n>& patch,
                               const MixedFunctionSpace<Basis>& space)
{
    // Without the faces coupled, the pattern would grow with each new face
    if (!couple_faces)
        throw std::invalid_argument("Assembler: "
                                    "a ghost penalty needs the faces coupled");

    if (space.piola()) {
        // The divergence of a velocity mapped by Piola is physical on any map
        // smooth across the knot lines, as an affine one or one in closed
        // form
        if (!patch.is_affine() && patch.has_control_points())
            throw std::invalid_argument("Assembler: "
                                        "a mixed ghost penalty needs an "
                                        "affine patch or a map in closed "
                                        "form");
    }
    else {
        // On a diagonal map the derivatives along the directions add up into
        // the physical divergence, the map fitted to the control points
        // within rounding
        using Scalar = typename Basis::Scalar;
        const Eigen::Matrix<Scalar, n, Basis::dimension>& linear =
            patch.linear_part();
        const bool diagonal =
            linear.isDiagonal(4096 * std::numeric_limits<Scalar>::epsilon());

        if (!patch.is_affine() || !diagonal)
            throw std::invalid_argument("Assembler: "
                                        "a mixed ghost penalty needs an "
                                        "affine patch with a diagonal map");
    }

    if (space.num_fields() != n + 1)
        throw std::invalid_argument("Assembler: "
                                    "a mixed ghost penalty needs the "
                                    "components of the velocity and the "
                                    "pressure as the fields of the space");

    // A repeated knot would let lower derivatives jump unpenalized
    for (std::size_t field = 0; field <= n; ++field) {
        if (!simple_interior_knots(space.field(field).basis().grid()))
            throw std::invalid_argument("Assembler: "
                                        "a ghost penalty needs simple "
                                        "interior knots");
    }

    return space.field(n).basis();
}

/// @brief Whether a list of conditions holds one twice
template<typename Conditions>
bool repeats(const Conditions& conditions)
{
    for (std::size_t k = 0; k < conditions.size(); ++k) {
        for (std::size_t j = 0; j < k; ++j) {
            if (&conditions[j].get() == &conditions[k].get())
                return true;
        }
    }

    return false;
}

} // namespace

template<typename Basis, std::size_t n>
Assembler<Basis, n>::Assembler(const FunctionSpace<Basis>& space,
                               const Patch<Basis, n>& patch,
                               bool couple_faces)
    : Assembler(MixedFunctionSpace<Basis>(std::vector{std::cref(space)}),
                patch, couple_faces)
{
}

template<typename Basis, std::size_t n>
Assembler<Basis, n>::Assembler(const MixedFunctionSpace<Basis>& space,
                               const Patch<Basis, n>& patch,
                               bool couple_faces)
    : space_(space), patch_(patch), couple_faces_(couple_faces),
      first_multipliers_{space.num_dofs()}
{
    // Sparsity pattern: K_ij can only be non-zero when functions i and j
    // share an element, and a term on a face pairs the functions of its two
    // cells, so with the faces coupled, so do the cells of every interior
    // face of the grid
    std::vector<PetscInt> offsets;
    std::vector<PetscInt> columns;
    sparsity_pattern(space, patch, couple_faces, offsets, columns);
    create_system(offsets, columns);
}

template<typename Basis, std::size_t n>
Assembler<Basis, n>::Assembler(const FunctionSpace<Basis>& space,
                               const Patch<Basis, n>& patch,
                               bool couple_faces, Multipliers multipliers,
                               SkeletonMultipliers skeleton_multipliers)
    requires (dim == 2)
    : Assembler(MixedFunctionSpace<Basis>(std::vector{std::cref(space)}),
                patch, couple_faces, std::move(multipliers),
                std::move(skeleton_multipliers))
{
}

template<typename Basis, std::size_t n>
Assembler<Basis, n>::Assembler(const MixedFunctionSpace<Basis>& space,
                               const Patch<Basis, n>& patch,
                               bool couple_faces, Multipliers multipliers,
                               SkeletonMultipliers skeleton_multipliers)
    requires (dim == 2)
    : space_(space), patch_(patch), couple_faces_(couple_faces),
      multipliers_(std::move(multipliers)),
      skeleton_multipliers_(std::move(skeleton_multipliers)),
      first_multipliers_{space.num_dofs()}
{
    // Each condition once, as the passes find its multipliers by its
    // address
    if (repeats(multipliers_) || repeats(skeleton_multipliers_))
        throw std::invalid_argument("Assembler: "
                                    "each condition must be given once");

    for (const LagrangeMultiplierCondition<Basis, n>& condition :
         multipliers_)
        first_multipliers_.push_back(first_multipliers_.back()
                                     + condition.num_multipliers());

    for (const SkeletonMultiplierCondition<Basis, n>& condition :
         skeleton_multipliers_)
        first_multipliers_.push_back(first_multipliers_.back()
                                     + condition.num_multipliers());

    // As without multipliers, and B_ij can only be non-zero when multiplier
    // i is active on a cell of function j
    std::vector<PetscInt> offsets;
    std::vector<PetscInt> columns;
    sparsity_pattern(space, patch, couple_faces, offsets, columns);
    add_multipliers(space, multipliers_, skeleton_multipliers_, offsets,
                    columns);
    create_system(offsets, columns);
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::create_system(const std::vector<PetscInt>& offsets,
                                        const std::vector<PetscInt>& columns)
{
    const int num_unknowns = first_multipliers_.back();

    // The compressed rows of the pattern preallocate the tangent, its
    // explicit zeros the only entries a write may reach. The block size
    // tells the solvers which degrees of freedom are components of one
    // function, in blocks only when the space has a single field and there
    // are no multipliers
    const int block_size = space_.num_fields() == 1 && multipliers_.empty()
                                   && skeleton_multipliers_.empty()
                               ? space_.field(0).block_size()
                               : 1;

    check_petsc(MatCreate(PETSC_COMM_SELF, &tangent_));
    check_petsc(MatSetSizes(tangent_, num_unknowns, num_unknowns,
                            num_unknowns, num_unknowns));
    check_petsc(MatSetBlockSize(tangent_, block_size));
    check_petsc(MatSetType(tangent_, MATSEQAIJ));
    check_petsc(MatSeqAIJSetPreallocationCSR(tangent_, offsets.data(),
                                             columns.data(), nullptr));

    // The mass shares the pattern, and both read local matrices by columns,
    // as Eigen stores them, and refuse entries outside the pattern. They
    // skip the zero entries, such as the blocks of the fields a term does
    // not couple, whose places the explicit zeros of the pattern keep
    check_petsc(MatDuplicate(tangent_, MAT_SHARE_NONZERO_PATTERN, &mass_));

    for (Mat matrix : {tangent_, mass_}) {
        check_petsc(MatSetOption(matrix, MAT_ROW_ORIENTED, PETSC_FALSE));
        check_petsc(MatSetOption(matrix, MAT_NEW_NONZERO_ALLOCATION_ERR,
                                 PETSC_TRUE));
        check_petsc(MatSetOption(matrix, MAT_IGNORE_ZERO_ENTRIES,
                                 PETSC_TRUE));
    }

    // The residual follows the rows, with their block size
    check_petsc(MatCreateVecs(tangent_, nullptr, &residual_));
    check_petsc(VecZeroEntries(residual_));
}

template<typename Basis, std::size_t n>
Assembler<Basis, n>::~Assembler()
{
    // A destructor must not throw, so a failure is left to PETSc to report
    static_cast<void>(MatDestroy(&mass_));
    static_cast<void>(MatDestroy(&tangent_));
    static_cast<void>(VecDestroy(&residual_));
    static_cast<void>(MatDestroy(&kept_));
}

template<typename Basis, std::size_t n>
template<std::derived_from<Element<Basis, n>> E>
void Assembler<Basis, n>::assemble_tangent(
    const E& element, const QuadratureDomain<Scalar, dim>& quadrature,
    const Eigen::MatrixX<Scalar>& source, Vec coefficients)
{
    // Every cell weighted by one
    const Eigen::VectorX<Scalar> ones =
        Eigen::VectorX<Scalar>::Ones(space_.num_elements());

    assemble_tangent(element, quadrature, source, ones, coefficients);
}

template<typename Basis, std::size_t n>
template<std::derived_from<Element<Basis, n>> E>
void Assembler<Basis, n>::assemble_tangent(
    const E& element, const QuadratureDomain<Scalar, dim>& quadrature,
    const Eigen::MatrixX<Scalar>& source,
    const Eigen::VectorX<Scalar>& cell_weights, Vec coefficients)
{
    check_element_data(source, cell_weights, quadrature.num_points(),
                       space_.num_elements());
    check_coefficients(coefficients);

    const Entries entries(coefficients);
    Eigen::MatrixX<Scalar> sources;
    Eigen::VectorX<Scalar> cell_coefficients;
    Eigen::MatrixX<Scalar> local;
    std::vector<int> dofs;

    visit_cells(patch_, space_, element.flags(), quadrature, cell_weights,
                [&](int cell, int first, int count, const auto& values,
                    const auto& weights) {
                    space_.dofs_on_element(cell, dofs);
                    entries.gather(dofs, cell_coefficients);
                    sources = source.middleRows(first, count);
                    element.local_tangent(values, weights, sources,
                                          cell_coefficients, local);
                    add_to_matrix(tangent_, dofs, local);
                });

    finalize(tangent_);
}

template<typename Basis, std::size_t n>
template<std::derived_from<Element<Basis, n>> E>
void Assembler<Basis, n>::assemble_residual(
    const E& element, const QuadratureDomain<Scalar, dim>& quadrature,
    const Eigen::MatrixX<Scalar>& source, Vec coefficients)
{
    // Every cell weighted by one
    const Eigen::VectorX<Scalar> ones =
        Eigen::VectorX<Scalar>::Ones(space_.num_elements());

    assemble_residual(element, quadrature, source, ones, coefficients);
}

template<typename Basis, std::size_t n>
template<std::derived_from<Element<Basis, n>> E>
void Assembler<Basis, n>::assemble_residual(
    const E& element, const QuadratureDomain<Scalar, dim>& quadrature,
    const Eigen::MatrixX<Scalar>& source,
    const Eigen::VectorX<Scalar>& cell_weights, Vec coefficients)
{
    check_element_data(source, cell_weights, quadrature.num_points(),
                       space_.num_elements());
    check_coefficients(coefficients);

    const Entries entries(coefficients);
    Eigen::MatrixX<Scalar> sources;
    Eigen::VectorX<Scalar> cell_coefficients;
    Eigen::VectorX<Scalar> local;
    std::vector<int> dofs;

    visit_cells(patch_, space_, element.flags(), quadrature, cell_weights,
                [&](int cell, int first, int count, const auto& values,
                    const auto& weights) {
                    space_.dofs_on_element(cell, dofs);
                    entries.gather(dofs, cell_coefficients);
                    sources = source.middleRows(first, count);
                    element.local_residual(values, weights, sources,
                                           cell_coefficients, local);
                    add_to_residual(dofs, local);
                });

    finalize(residual_);
}

template<typename Basis, std::size_t n>
template<std::derived_from<Element<Basis, n>> E>
void Assembler<Basis, n>::assemble_mass(
    const E& element, const QuadratureDomain<Scalar, dim>& quadrature)
{
    // Every cell weighted by one
    const Eigen::VectorX<Scalar> ones =
        Eigen::VectorX<Scalar>::Ones(space_.num_elements());

    assemble_mass(element, quadrature, ones);
}

template<typename Basis, std::size_t n>
template<std::derived_from<Element<Basis, n>> E>
void Assembler<Basis, n>::assemble_mass(
    const E& element, const QuadratureDomain<Scalar, dim>& quadrature,
    const Eigen::VectorX<Scalar>& cell_weights)
{
    check_cell_weights(cell_weights, space_.num_elements());

    Eigen::MatrixX<Scalar> local;
    std::vector<int> dofs;

    visit_cells(patch_, space_, element.flags(), quadrature, cell_weights,
                [&](int cell, int, int, const auto& values,
                    const auto& weights) {
                    element.local_mass(values, weights, local);
                    space_.dofs_on_element(cell, dofs);
                    add_to_matrix(mass_, dofs, local);
                });

    finalize(mass_);
}

template<typename Basis, std::size_t n>
template<std::derived_from<Condition<Basis, n>> C>
void Assembler<Basis, n>::assemble_tangent(
    const C& condition, const QuadratureBoundary<Scalar, dim>& quadrature,
    const Eigen::VectorX<Scalar>& data, Vec coefficients)
{
    add_condition_tangent(condition, quadrature, nullptr, 0, data,
                          coefficients);
}

template<typename Basis, std::size_t n>
template<std::derived_from<Condition<Basis, n>> C>
void Assembler<Basis, n>::assemble_residual(
    const C& condition, const QuadratureBoundary<Scalar, dim>& quadrature,
    const Eigen::VectorX<Scalar>& data, Vec coefficients)
{
    add_condition_residual(condition, quadrature, nullptr, 0, data,
                           coefficients);
}

template<typename Basis, std::size_t n>
template<std::derived_from<Condition<Basis, n>> C>
void Assembler<Basis, n>::assemble_tangent(
    const C& condition, const QuadratureBoundary<Scalar, dim>& quadrature,
    const BoundaryProjection<Scalar>& projection, int order,
    const Eigen::VectorX<Scalar>& data, Vec coefficients) requires (dim == 2)
{
    add_condition_tangent(condition, quadrature, &projection, order, data,
                          coefficients);
}

template<typename Basis, std::size_t n>
template<std::derived_from<Condition<Basis, n>> C>
void Assembler<Basis, n>::assemble_residual(
    const C& condition, const QuadratureBoundary<Scalar, dim>& quadrature,
    const BoundaryProjection<Scalar>& projection, int order,
    const Eigen::VectorX<Scalar>& data, Vec coefficients) requires (dim == 2)
{
    add_condition_residual(condition, quadrature, &projection, order, data,
                           coefficients);
}

template<typename Basis, std::size_t n>
template<std::derived_from<Condition<Basis, n>> C>
void Assembler<Basis, n>::add_condition_tangent(
    const C& condition, const QuadratureBoundary<Scalar, dim>& quadrature,
    const BoundaryProjection<Scalar>* projection, int order,
    const Eigen::VectorX<Scalar>& data, Vec coefficients)
{
    check_condition_data(data, projection, order, quadrature.num_points());
    check_coefficients(coefficients);

    const Entries entries(coefficients);
    Eigen::VectorX<Scalar> imposed;
    Eigen::VectorX<Scalar> cell_coefficients;
    Eigen::MatrixX<Scalar> local;
    std::vector<int> dofs;

    visit_boundary_cells(
        patch_, space_, condition.flags(), quadrature, projection, order,
        [&](int cell, int first, int count, const auto& values,
            const auto& shifted, const auto& weights, const auto& normals) {
            space_.dofs_on_element(cell, dofs);
            entries.gather(dofs, cell_coefficients);
            imposed = data.segment(first, count);
            condition.local_tangent(values, shifted, weights, normals,
                                    imposed, cell_coefficients, local);
            add_to_matrix(tangent_, dofs, local);
        });

    finalize(tangent_);
}

template<typename Basis, std::size_t n>
template<std::derived_from<Condition<Basis, n>> C>
void Assembler<Basis, n>::add_condition_residual(
    const C& condition, const QuadratureBoundary<Scalar, dim>& quadrature,
    const BoundaryProjection<Scalar>* projection, int order,
    const Eigen::VectorX<Scalar>& data, Vec coefficients)
{
    check_condition_data(data, projection, order, quadrature.num_points());
    check_coefficients(coefficients);

    const Entries entries(coefficients);
    Eigen::VectorX<Scalar> imposed;
    Eigen::VectorX<Scalar> cell_coefficients;
    Eigen::VectorX<Scalar> local;
    std::vector<int> dofs;

    visit_boundary_cells(
        patch_, space_, condition.flags(), quadrature, projection, order,
        [&](int cell, int first, int count, const auto& values,
            const auto& shifted, const auto& weights, const auto& normals) {
            space_.dofs_on_element(cell, dofs);
            entries.gather(dofs, cell_coefficients);
            imposed = data.segment(first, count);
            condition.local_residual(values, shifted, weights, normals,
                                     imposed, cell_coefficients, local);
            add_to_residual(dofs, local);
        });

    finalize(residual_);
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::assemble_tangent(
    const SkeletonGhostPenalty<Basis, n>& penalty,
    const QuadratureSkeleton<Scalar, dim>& quadrature, Vec coefficients)
    requires (dim == 2)
{
    const std::vector<std::reference_wrapper<const Basis>> bases =
        ghost_bases(couple_faces_, patch_, space_, penalty);
    check_coefficients(coefficients);

    const Entries entries(coefficients);
    Eigen::VectorX<Scalar> face_coefficients;
    Eigen::MatrixX<Scalar> local;
    Eigen::MatrixX<Scalar> folded;
    std::vector<int> dofs;
    std::vector<int> positions;

    visit_ghost_faces(
        patch_, space_, penalty.flags(), quadrature, bases,
        [&](int cell_before, int cell_after, const auto& before,
            const auto& after, const auto& weights, int order) {
            face_dofs(cell_before, cell_after, dofs, positions);
            entries.gather(dofs, positions, face_coefficients);
            penalty.local_tangent(before, after, weights, order,
                                  face_coefficients, local);

            fold_face(local, positions, std::ssize(dofs), folded);
            add_to_matrix(tangent_, dofs, folded);
        });

    finalize(tangent_);
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::assemble_residual(
    const SkeletonGhostPenalty<Basis, n>& penalty,
    const QuadratureSkeleton<Scalar, dim>& quadrature, Vec coefficients)
    requires (dim == 2)
{
    const std::vector<std::reference_wrapper<const Basis>> bases =
        ghost_bases(couple_faces_, patch_, space_, penalty);
    check_coefficients(coefficients);

    // The residual is the tangent times the coefficients, so it vanishes at
    // zero coefficients, where a linear problem assembles its load
    if (all_zero(coefficients))
        return;

    const Entries entries(coefficients);
    Eigen::VectorX<Scalar> face_coefficients;
    Eigen::VectorX<Scalar> local;
    Eigen::VectorX<Scalar> folded;
    std::vector<int> dofs;
    std::vector<int> positions;

    visit_ghost_faces(
        patch_, space_, penalty.flags(), quadrature, bases,
        [&](int cell_before, int cell_after, const auto& before,
            const auto& after, const auto& weights, int order) {
            face_dofs(cell_before, cell_after, dofs, positions);
            entries.gather(dofs, positions, face_coefficients);
            penalty.local_residual(before, after, weights, order,
                                   face_coefficients, local);

            fold_face(local, positions, std::ssize(dofs), folded);
            add_to_residual(dofs, folded);
        });

    finalize(residual_);
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::assemble_tangent(
    const SkeletonMixedGhostPenalty<Basis, n>& penalty,
    const QuadratureSkeleton<Scalar, dim>& quadrature, Vec coefficients)
    requires (dim == 2)
{
    const Basis& pressure = mixed_ghost_basis(couple_faces_, patch_, space_);
    check_coefficients(coefficients);

    const Entries entries(coefficients);
    Eigen::VectorX<Scalar> face_coefficients;
    Eigen::MatrixX<Scalar> local;
    Eigen::MatrixX<Scalar> folded;
    std::vector<int> dofs;
    std::vector<int> positions;

    visit_mixed_ghost_faces(
        patch_, space_, penalty.flags(), quadrature, pressure,
        [&](int cell_before, int cell_after, const auto& before,
            const auto& after, const auto& weights, int degree) {
            face_dofs(cell_before, cell_after, dofs, positions);
            entries.gather(dofs, positions, face_coefficients);
            penalty.local_tangent(before, after, weights, degree,
                                  face_coefficients, local);

            fold_face(local, positions, std::ssize(dofs), folded);
            add_to_matrix(tangent_, dofs, folded);
        });

    finalize(tangent_);
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::assemble_residual(
    const SkeletonMixedGhostPenalty<Basis, n>& penalty,
    const QuadratureSkeleton<Scalar, dim>& quadrature, Vec coefficients)
    requires (dim == 2)
{
    const Basis& pressure = mixed_ghost_basis(couple_faces_, patch_, space_);
    check_coefficients(coefficients);

    // The residual is the tangent times the coefficients, so it vanishes at
    // zero coefficients, where a linear problem assembles its load
    if (all_zero(coefficients))
        return;

    const Entries entries(coefficients);
    Eigen::VectorX<Scalar> face_coefficients;
    Eigen::VectorX<Scalar> local;
    Eigen::VectorX<Scalar> folded;
    std::vector<int> dofs;
    std::vector<int> positions;

    visit_mixed_ghost_faces(
        patch_, space_, penalty.flags(), quadrature, pressure,
        [&](int cell_before, int cell_after, const auto& before,
            const auto& after, const auto& weights, int degree) {
            face_dofs(cell_before, cell_after, dofs, positions);
            entries.gather(dofs, positions, face_coefficients);
            penalty.local_residual(before, after, weights, degree,
                                   face_coefficients, local);

            fold_face(local, positions, std::ssize(dofs), folded);
            add_to_residual(dofs, folded);
        });

    finalize(residual_);
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::assemble_tangent(
    const VolumeGhostPenalty<Basis, n>& penalty,
    const QuadratureSkeleton<Scalar, dim>& faces,
    const QuadratureDomain<Scalar, dim>& cells, Vec coefficients)
    requires (dim == 2)
{
    check_volume_ghost(couple_faces_, patch_, space_, penalty);
    check_coefficients(coefficients);

    const Entries entries(coefficients);
    Eigen::VectorX<Scalar> face_coefficients;
    Eigen::MatrixX<Scalar> local;
    Eigen::MatrixX<Scalar> folded;
    std::vector<int> dofs;
    std::vector<int> positions;

    visit_ghost_patches(
        patch_, space_, penalty.flags(), faces, cells,
        [&](int cell_before, int cell_after, const auto& before,
            const auto& after_in_before, const auto& before_in_after,
            const auto& after, const auto& weights_before,
            const auto& weights_after) {
            face_dofs(cell_before, cell_after, dofs, positions);
            entries.gather(dofs, positions, face_coefficients);
            penalty.local_tangent(before, after_in_before, before_in_after,
                                  after, weights_before, weights_after,
                                  face_coefficients, local);

            fold_face(local, positions, std::ssize(dofs), folded);
            add_to_matrix(tangent_, dofs, folded);
        });

    finalize(tangent_);
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::assemble_residual(
    const VolumeGhostPenalty<Basis, n>& penalty,
    const QuadratureSkeleton<Scalar, dim>& faces,
    const QuadratureDomain<Scalar, dim>& cells, Vec coefficients)
    requires (dim == 2)
{
    check_volume_ghost(couple_faces_, patch_, space_, penalty);
    check_coefficients(coefficients);

    // The residual is the tangent times the coefficients, so it vanishes at
    // zero coefficients, where a linear problem assembles its load
    if (all_zero(coefficients))
        return;

    const Entries entries(coefficients);
    Eigen::VectorX<Scalar> face_coefficients;
    Eigen::VectorX<Scalar> local;
    Eigen::VectorX<Scalar> folded;
    std::vector<int> dofs;
    std::vector<int> positions;

    visit_ghost_patches(
        patch_, space_, penalty.flags(), faces, cells,
        [&](int cell_before, int cell_after, const auto& before,
            const auto& after_in_before, const auto& before_in_after,
            const auto& after, const auto& weights_before,
            const auto& weights_after) {
            face_dofs(cell_before, cell_after, dofs, positions);
            entries.gather(dofs, positions, face_coefficients);
            penalty.local_residual(before, after_in_before, before_in_after,
                                   after, weights_before, weights_after,
                                   face_coefficients, local);

            fold_face(local, positions, std::ssize(dofs), folded);
            add_to_residual(dofs, folded);
        });

    finalize(residual_);
}

template<typename Basis, std::size_t n>
template<std::derived_from<SkeletonCondition<Basis, n>> C>
void Assembler<Basis, n>::assemble_tangent(
    const C& condition, const QuadratureSkeleton<Scalar, dim>& quadrature,
    const Eigen::VectorX<Scalar>& data,
    const Eigen::VectorX<Scalar>& cell_weights, Vec coefficients)
    requires (dim == 2)
{
    add_skeleton_condition_tangent(condition, quadrature, nullptr, 0, data,
                                   cell_weights, coefficients);
}

template<typename Basis, std::size_t n>
template<std::derived_from<SkeletonCondition<Basis, n>> C>
void Assembler<Basis, n>::assemble_residual(
    const C& condition, const QuadratureSkeleton<Scalar, dim>& quadrature,
    const Eigen::VectorX<Scalar>& data,
    const Eigen::VectorX<Scalar>& cell_weights, Vec coefficients)
    requires (dim == 2)
{
    add_skeleton_condition_residual(condition, quadrature, nullptr, 0, data,
                                    cell_weights, coefficients);
}

template<typename Basis, std::size_t n>
template<std::derived_from<SkeletonCondition<Basis, n>> C>
void Assembler<Basis, n>::assemble_tangent(
    const C& condition, const QuadratureSkeleton<Scalar, dim>& quadrature,
    const BoundaryProjection<Scalar>& projection, int order,
    const Eigen::VectorX<Scalar>& data,
    const Eigen::VectorX<Scalar>& cell_weights, Vec coefficients)
    requires (dim == 2)
{
    add_skeleton_condition_tangent(condition, quadrature, &projection, order,
                                   data, cell_weights, coefficients);
}

template<typename Basis, std::size_t n>
template<std::derived_from<SkeletonCondition<Basis, n>> C>
void Assembler<Basis, n>::assemble_residual(
    const C& condition, const QuadratureSkeleton<Scalar, dim>& quadrature,
    const BoundaryProjection<Scalar>& projection, int order,
    const Eigen::VectorX<Scalar>& data,
    const Eigen::VectorX<Scalar>& cell_weights, Vec coefficients)
    requires (dim == 2)
{
    add_skeleton_condition_residual(condition, quadrature, &projection, order,
                                    data, cell_weights, coefficients);
}

template<typename Basis, std::size_t n>
template<std::derived_from<SkeletonCondition<Basis, n>> C>
void Assembler<Basis, n>::add_skeleton_condition_tangent(
    const C& condition, const QuadratureSkeleton<Scalar, dim>& quadrature,
    const BoundaryProjection<Scalar>* projection, int order,
    const Eigen::VectorX<Scalar>& data,
    const Eigen::VectorX<Scalar>& cell_weights, Vec coefficients)
    requires (dim == 2)
{
    check_skeleton_data(couple_faces_, data, projection, order, cell_weights,
                        quadrature.num_points(), space_.num_elements());
    check_coefficients(coefficients);

    const Entries entries(coefficients);
    Eigen::VectorX<Scalar> imposed;
    Eigen::VectorX<Scalar> face_coefficients;
    Eigen::MatrixX<Scalar> local;
    Eigen::MatrixX<Scalar> folded;
    std::vector<int> dofs;
    std::vector<int> positions;

    visit_jump_faces(
        patch_, space_, condition.flags(), quadrature, projection, order,
        cell_weights,
        [&](int cell_before, int cell_after, int first, int count,
            const auto& before, const auto& after, const auto& shifted_before,
            const auto& shifted_after, const auto& side_weights,
            const auto& weights, const auto& normals) {
            face_dofs(cell_before, cell_after, dofs, positions);
            entries.gather(dofs, positions, face_coefficients);
            imposed = data.segment(first, count);
            condition.local_tangent(before, after, shifted_before,
                                    shifted_after, side_weights, weights,
                                    normals, imposed, face_coefficients,
                                    local);

            fold_face(local, positions, std::ssize(dofs), folded);
            add_to_matrix(tangent_, dofs, folded);
        });

    finalize(tangent_);
}

template<typename Basis, std::size_t n>
template<std::derived_from<SkeletonCondition<Basis, n>> C>
void Assembler<Basis, n>::add_skeleton_condition_residual(
    const C& condition, const QuadratureSkeleton<Scalar, dim>& quadrature,
    const BoundaryProjection<Scalar>* projection, int order,
    const Eigen::VectorX<Scalar>& data,
    const Eigen::VectorX<Scalar>& cell_weights, Vec coefficients)
    requires (dim == 2)
{
    check_skeleton_data(couple_faces_, data, projection, order, cell_weights,
                        quadrature.num_points(), space_.num_elements());
    check_coefficients(coefficients);

    const Entries entries(coefficients);
    Eigen::VectorX<Scalar> imposed;
    Eigen::VectorX<Scalar> face_coefficients;
    Eigen::VectorX<Scalar> local;
    Eigen::VectorX<Scalar> folded;
    std::vector<int> dofs;
    std::vector<int> positions;

    visit_jump_faces(
        patch_, space_, condition.flags(), quadrature, projection, order,
        cell_weights,
        [&](int cell_before, int cell_after, int first, int count,
            const auto& before, const auto& after, const auto& shifted_before,
            const auto& shifted_after, const auto& side_weights,
            const auto& weights, const auto& normals) {
            face_dofs(cell_before, cell_after, dofs, positions);
            entries.gather(dofs, positions, face_coefficients);
            imposed = data.segment(first, count);
            condition.local_residual(before, after, shifted_before,
                                     shifted_after, side_weights, weights,
                                     normals, imposed, face_coefficients,
                                     local);

            fold_face(local, positions, std::ssize(dofs), folded);
            add_to_residual(dofs, folded);
        });

    finalize(residual_);
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::assemble_tangent(
    const LagrangeMultiplierCondition<Basis, n>& condition)
    requires (dim == 2)
{
    const int first_unknown = first_multiplier(condition);
    Eigen::MatrixX<Scalar> coupling;
    std::vector<int> dofs;
    std::vector<int> multipliers;

    visit_boundary_cells(
        patch_, space_, condition.flags(), condition.quadrature(), nullptr, 0,
        [&](int cell, int first, int count, const auto& values, const auto&,
            const auto& weights, const auto& normals) {
            space_.dofs_on_element(cell, dofs);
            condition.active_on(first, count, multipliers);

            for (int& multiplier : multipliers)
                multiplier += first_unknown;

            // B in the rows of the multipliers, and Bᵀ in their columns
            condition.local_coupling(values, weights, normals, first,
                                     coupling);
            add_to_matrix(tangent_, multipliers, dofs, coupling);
            add_to_matrix(tangent_, dofs, multipliers, coupling.transpose());
        });

    finalize(tangent_);
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::assemble_residual(
    const LagrangeMultiplierCondition<Basis, n>& condition,
    const Eigen::VectorX<Scalar>& data, Vec coefficients) requires (dim == 2)
{
    const int first_unknown = first_multiplier(condition);
    check_condition_data<Scalar>(data, nullptr, 0,
                                 condition.quadrature().num_points());
    check_coefficients(coefficients);

    const Entries entries(coefficients);
    Eigen::VectorX<Scalar> imposed;
    Eigen::VectorX<Scalar> cell_coefficients;
    Eigen::VectorX<Scalar> cell_multipliers;
    Eigen::VectorX<Scalar> load;
    Eigen::MatrixX<Scalar> coupling;
    std::vector<int> dofs;
    std::vector<int> multipliers;

    visit_boundary_cells(
        patch_, space_, condition.flags(), condition.quadrature(), nullptr, 0,
        [&](int cell, int first, int count, const auto& values, const auto&,
            const auto& weights, const auto& normals) {
            space_.dofs_on_element(cell, dofs);
            condition.active_on(first, count, multipliers);

            for (int& multiplier : multipliers)
                multiplier += first_unknown;

            entries.gather(dofs, cell_coefficients);
            entries.gather(multipliers, cell_multipliers);
            imposed = data.segment(first, count);
            condition.local_coupling(values, weights, normals, first,
                                     coupling);
            condition.local_load(weights, imposed, first, load);

            // R_u += Bᵀ λ in the rows of the space, and R_λ = B u − G in
            // those of the multipliers
            add_to_residual(dofs, coupling.transpose() * cell_multipliers);
            add_to_residual(multipliers,
                            coupling * cell_coefficients - load);
        });

    finalize(residual_);
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::assemble_tangent(
    const SkeletonMultiplierCondition<Basis, n>& condition,
    const Eigen::VectorX<Scalar>& cell_weights) requires (dim == 2)
{
    check_skeleton_multipliers(condition, cell_weights);
    const int first_unknown = first_multiplier(condition);

    Eigen::MatrixX<Scalar> local;
    Eigen::MatrixX<Scalar> folded;
    Eigen::MatrixX<Scalar> coupling;
    Eigen::MatrixX<Scalar> constraint;
    Eigen::MatrixX<Scalar> pinning;
    Eigen::VectorX<Scalar> load;
    std::vector<int> dofs;
    std::vector<int> positions;
    std::vector<int> multipliers;

    visit_jump_faces(
        patch_, space_, condition.flags(), condition.quadrature(),
        &condition.projection(), condition.order(), cell_weights,
        [&](int cell_before, int cell_after, int first, int count,
            const auto& before, const auto& after, const auto& shifted_before,
            const auto& shifted_after, const auto& side_weights,
            const auto& weights, const auto& normals) {
            face_dofs(cell_before, cell_after, dofs, positions);
            condition.active_on(first, count, multipliers);

            for (int& multiplier : multipliers)
                multiplier += first_unknown;

            // The velocity terms in the rows and columns of both cells
            condition.local_tangent(before, after, shifted_before,
                                    shifted_after, side_weights, weights,
                                    normals, first, local);
            fold_face(local, positions, std::ssize(dofs), folded);
            add_to_matrix(tangent_, dofs, folded);

            // B in the rows of the multipliers and C in their columns, the
            // load of the constraint aside, as the data are not needed
            condition.local_constraint(
                shifted_before, shifted_after, side_weights, weights,
                normals, Eigen::MatrixX<Scalar>::Zero(count, n), first,
                constraint, load);
            fold_columns(constraint, positions, std::ssize(dofs), folded);
            add_to_matrix(tangent_, multipliers, dofs, folded);

            condition.local_coupling(before, after, side_weights, weights,
                                     normals, first, coupling);
            fold_columns(coupling, positions, std::ssize(dofs), folded);
            add_to_matrix(tangent_, dofs, multipliers, folded.transpose());

            // P between the multipliers, which the stabilization and the
            // loops tie to the pressure
            if (!condition.loops().empty()
                || condition.stabilization() > 0) {
                condition.local_pinning(before, after, side_weights, weights,
                                        first, pinning);
                add_to_matrix(tangent_, multipliers, pinning);
            }
        });

    finalize(tangent_);
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::assemble_residual(
    const SkeletonMultiplierCondition<Basis, n>& condition,
    const Eigen::MatrixX<Scalar>& data,
    const Eigen::VectorX<Scalar>& cell_weights, Vec coefficients)
    requires (dim == 2)
{
    check_skeleton_multipliers(condition, cell_weights);

    if (data.rows() != condition.quadrature().num_points()
        || data.cols() != static_cast<Eigen::Index>(n))
        throw std::invalid_argument("Assembler: "
                                    "the data must have a row per point and "
                                    "a column per component");

    check_coefficients(coefficients);
    const int first_unknown = first_multiplier(condition);

    const Entries entries(coefficients);
    Eigen::MatrixX<Scalar> imposed;
    Eigen::MatrixX<Scalar> local;
    Eigen::MatrixX<Scalar> coupling;
    Eigen::MatrixX<Scalar> constraint;
    Eigen::MatrixX<Scalar> pinning;
    Eigen::VectorX<Scalar> local_load;
    Eigen::VectorX<Scalar> constraint_load;
    Eigen::VectorX<Scalar> face_coefficients;
    Eigen::VectorX<Scalar> multiplier_coefficients;
    Eigen::VectorX<Scalar> folded;
    std::vector<int> dofs;
    std::vector<int> positions;
    std::vector<int> multipliers;

    visit_jump_faces(
        patch_, space_, condition.flags(), condition.quadrature(),
        &condition.projection(), condition.order(), cell_weights,
        [&](int cell_before, int cell_after, int first, int count,
            const auto& before, const auto& after, const auto& shifted_before,
            const auto& shifted_after, const auto& side_weights,
            const auto& weights, const auto& normals) {
            face_dofs(cell_before, cell_after, dofs, positions);
            condition.active_on(first, count, multipliers);

            for (int& multiplier : multipliers)
                multiplier += first_unknown;

            entries.gather(dofs, positions, face_coefficients);
            entries.gather(multipliers, multiplier_coefficients);
            imposed = data.middleRows(first, count);

            condition.local_tangent(before, after, shifted_before,
                                    shifted_after, side_weights, weights,
                                    normals, first, local);
            condition.local_load(before, after, shifted_before,
                                 shifted_after, side_weights, weights,
                                 normals, imposed, first, local_load);
            condition.local_coupling(before, after, side_weights, weights,
                                     normals, first, coupling);
            condition.local_constraint(shifted_before, shifted_after,
                                       side_weights, weights, normals,
                                       imposed, first, constraint,
                                       constraint_load);
            condition.local_pinning(before, after, side_weights, weights,
                                    first, pinning);

            // R_u += K u − F + Cᵀ λ in the rows of both cells, and
            // R_λ = B u + P λ − G in those of the multipliers
            fold_face(Eigen::VectorX<Scalar>(
                          local * face_coefficients - local_load
                          + coupling.transpose() * multiplier_coefficients),
                      positions, std::ssize(dofs), folded);
            add_to_residual(dofs, folded);
            add_to_residual(multipliers,
                            constraint * face_coefficients
                                + pinning * multiplier_coefficients
                                - constraint_load);
        });

    finalize(residual_);
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::check_skeleton_multipliers(
    const SkeletonMultiplierCondition<Basis, n>& condition,
    const Eigen::VectorX<Scalar>& cell_weights) const requires (dim == 2)
{
    // Without the faces coupled, the pattern would not reach across them
    if (!couple_faces_)
        throw std::invalid_argument("Assembler: "
                                    "a skeleton condition needs the faces "
                                    "coupled");

    check_projection(condition.projection(), condition.order(),
                     condition.quadrature().num_points());
    check_cell_weights(cell_weights, space_.num_elements());
}

template<typename Basis, std::size_t n>
int Assembler<Basis, n>::first_multiplier(
    const SkeletonMultiplierCondition<Basis, n>& condition) const
    requires (dim == 2)
{
    for (std::size_t k = 0; k < skeleton_multipliers_.size(); ++k) {
        if (&skeleton_multipliers_[k].get() == &condition)
            return first_multipliers_[multipliers_.size() + k];
    }

    throw std::invalid_argument("Assembler: "
                                "the condition must be given at "
                                "construction");
}

template<typename Basis, std::size_t n>
int Assembler<Basis, n>::first_multiplier(
    const LagrangeMultiplierCondition<Basis, n>& condition) const
{
    for (std::size_t k = 0; k < multipliers_.size(); ++k) {
        if (&multipliers_[k].get() == &condition)
            return first_multipliers_[k];
    }

    throw std::invalid_argument("Assembler: "
                                "the condition must be given at "
                                "construction");
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::check_coefficients(Vec coefficients) const
{
    PetscInt size = 0;
    check_petsc(VecGetSize(coefficients, &size));

    if (size != first_multipliers_.back())
        throw std::invalid_argument("Assembler: "
                                    "the coefficients must have one entry "
                                    "per unknown");
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::add_to_matrix(Mat matrix,
                                        std::span<const int> dofs,
                                        const Eigen::MatrixX<Scalar>& local)
{
    // The k-th degree of freedom pairs with row and column k
    add_to_matrix(matrix, dofs, dofs, local);
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::add_to_matrix(Mat matrix,
                                        std::span<const int> rows,
                                        std::span<const int> columns,
                                        const Eigen::MatrixX<Scalar>& local)
{
    const PetscInt num_rows = static_cast<PetscInt>(rows.size());
    const PetscInt num_columns = static_cast<PetscInt>(columns.size());

    // PETSc reads an entry for every pair, past the end of a local matrix
    // of another block size
    if (local.rows() != num_rows || local.cols() != num_columns)
        throw std::invalid_argument("Assembler: "
                                    "the local matrix must match the degrees "
                                    "of freedom of the space");

    check_petsc(MatSetValues(matrix, num_rows, rows.data(), num_columns,
                             columns.data(), local.data(), ADD_VALUES));
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::add_to_residual(std::span<const int> dofs,
                                          const Eigen::VectorX<Scalar>& local)
{
    // The k-th degree of freedom pairs with row k
    const PetscInt count = static_cast<PetscInt>(dofs.size());

    // PETSc reads an entry for every degree of freedom, past the end of a
    // local residual of another block size
    if (local.size() != count)
        throw std::invalid_argument("Assembler: "
                                    "the local residual must match the "
                                    "degrees of freedom of the space");

    check_petsc(VecSetValues(residual_, count, dofs.data(), local.data(),
                             ADD_VALUES));
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::finalize(Mat matrix)
{
    check_petsc(MatAssemblyBegin(matrix, MAT_FINAL_ASSEMBLY));
    check_petsc(MatAssemblyEnd(matrix, MAT_FINAL_ASSEMBLY));
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::finalize(Vec vector)
{
    check_petsc(VecAssemblyBegin(vector));
    check_petsc(VecAssemblyEnd(vector));
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::face_dofs(int before, int after,
                                    std::vector<int>& dofs,
                                    std::vector<int>& positions) const
{
    std::vector<int> after_dofs;
    space_.dofs_on_element(before, dofs);
    space_.dofs_on_element(after, after_dofs);

    // The rows of the cell before keep their places, and each row of the
    // cell after takes that of its degree of freedom in the cell before, or
    // a new one at the end
    const std::ptrdiff_t num_before = std::ssize(dofs);
    positions.resize(dofs.size());
    std::iota(positions.begin(), positions.end(), 0);

    for (const int dof : after_dofs) {
        const std::ptrdiff_t shared = std::distance(
            dofs.begin(), std::find(dofs.begin(), dofs.begin() + num_before,
                                    dof));

        if (shared < num_before) {
            positions.push_back(static_cast<int>(shared));
        }
        else {
            positions.push_back(static_cast<int>(dofs.size()));
            dofs.push_back(dof);
        }
    }
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::clear()
{
    // Only the stored values, so that the pattern stays
    check_petsc(MatZeroEntries(tangent_));
    check_petsc(MatZeroEntries(mass_));
    check_petsc(VecZeroEntries(residual_));
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::keep_tangent()
{
    // With the pattern of the tangent, so that it starts the next ones
    check_petsc(MatDestroy(&kept_));
    check_petsc(MatDuplicate(tangent_, MAT_COPY_VALUES, &kept_));
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::start_tangent()
{
    if (kept_ == nullptr)
        check_petsc(MatZeroEntries(tangent_));
    else
        check_petsc(MatCopy(kept_, tangent_, SAME_NONZERO_PATTERN));
}

template<typename Basis, std::size_t n>
void Assembler<Basis, n>::start_residual(Vec coefficients)
{
    check_coefficients(coefficients);

    // R_i = Σ_j K_ij c_j over the kept terms
    if (kept_ == nullptr)
        check_petsc(VecZeroEntries(residual_));
    else
        check_petsc(MatMult(kept_, coefficients, residual_));
}

template class Assembler<TensorBSpline<double, 2>, 2>;
template class Assembler<TensorBSpline<double, 3>, 3>;
template class Assembler<TensorNURBS<double, 2>, 2>;
template class Assembler<TensorNURBS<double, 3>, 3>;
template class Assembler<THBSpline<double, 2>, 2>;

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const PoissonElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_tangent(
    const PoissonElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const PoissonElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_tangent(
    const PoissonElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const PoissonElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const PoissonElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_tangent(
    const PoissonElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const PoissonElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_tangent(
    const PoissonElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const PoissonElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const PoissonElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_residual(
    const PoissonElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const PoissonElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_residual(
    const PoissonElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const PoissonElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const PoissonElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_residual(
    const PoissonElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const PoissonElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_residual(
    const PoissonElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const PoissonElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_mass(
    const PoissonElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_mass(
    const PoissonElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_mass(
    const PoissonElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_mass(
    const PoissonElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&);
template void Assembler<THBSpline<double, 2>, 2>::assemble_mass(
    const PoissonElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_mass(
    const PoissonElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::VectorX<double>&);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_mass(
    const PoissonElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::VectorX<double>&);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_mass(
    const PoissonElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::VectorX<double>&);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_mass(
    const PoissonElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::VectorX<double>&);
template void Assembler<THBSpline<double, 2>, 2>::assemble_mass(
    const PoissonElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::VectorX<double>&);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const StokesElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_tangent(
    const StokesElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const StokesElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_tangent(
    const StokesElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const StokesElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const StokesElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_tangent(
    const StokesElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const StokesElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_tangent(
    const StokesElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const StokesElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const StokesElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_residual(
    const StokesElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const StokesElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_residual(
    const StokesElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const StokesElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const StokesElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_residual(
    const StokesElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const StokesElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_residual(
    const StokesElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const StokesElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_mass(
    const StokesElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_mass(
    const StokesElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_mass(
    const StokesElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_mass(
    const StokesElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&);
template void Assembler<THBSpline<double, 2>, 2>::assemble_mass(
    const StokesElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_mass(
    const StokesElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::VectorX<double>&);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_mass(
    const StokesElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::VectorX<double>&);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_mass(
    const StokesElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::VectorX<double>&);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_mass(
    const StokesElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::VectorX<double>&);
template void Assembler<THBSpline<double, 2>, 2>::assemble_mass(
    const StokesElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::VectorX<double>&);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const GradDivElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_tangent(
    const GradDivElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const GradDivElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_tangent(
    const GradDivElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const GradDivElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const GradDivElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_tangent(
    const GradDivElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const GradDivElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_tangent(
    const GradDivElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const GradDivElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const GradDivElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_residual(
    const GradDivElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const GradDivElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_residual(
    const GradDivElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const GradDivElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const GradDivElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_residual(
    const GradDivElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const GradDivElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_residual(
    const GradDivElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const GradDivElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const ElasticityElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_tangent(
    const ElasticityElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const ElasticityElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_tangent(
    const ElasticityElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const ElasticityElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const ElasticityElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_tangent(
    const ElasticityElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const ElasticityElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_tangent(
    const ElasticityElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const ElasticityElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const ElasticityElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_residual(
    const ElasticityElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const ElasticityElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_residual(
    const ElasticityElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const ElasticityElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const ElasticityElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_residual(
    const ElasticityElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const ElasticityElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_residual(
    const ElasticityElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const ElasticityElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_mass(
    const ElasticityElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_mass(
    const ElasticityElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_mass(
    const ElasticityElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_mass(
    const ElasticityElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&);
template void Assembler<THBSpline<double, 2>, 2>::assemble_mass(
    const ElasticityElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_mass(
    const ElasticityElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::VectorX<double>&);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_mass(
    const ElasticityElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::VectorX<double>&);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_mass(
    const ElasticityElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::VectorX<double>&);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_mass(
    const ElasticityElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::VectorX<double>&);
template void Assembler<THBSpline<double, 2>, 2>::assemble_mass(
    const ElasticityElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::VectorX<double>&);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const StokesStabilizedElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_tangent(
    const StokesStabilizedElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const StokesStabilizedElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_tangent(
    const StokesStabilizedElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const StokesStabilizedElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const StokesStabilizedElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_tangent(
    const StokesStabilizedElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const StokesStabilizedElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_tangent(
    const StokesStabilizedElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const StokesStabilizedElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const StokesStabilizedElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_residual(
    const StokesStabilizedElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const StokesStabilizedElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_residual(
    const StokesStabilizedElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const StokesStabilizedElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const StokesStabilizedElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_residual(
    const StokesStabilizedElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const StokesStabilizedElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_residual(
    const StokesStabilizedElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const StokesStabilizedElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_mass(
    const StokesStabilizedElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_mass(
    const StokesStabilizedElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_mass(
    const StokesStabilizedElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_mass(
    const StokesStabilizedElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&);
template void Assembler<THBSpline<double, 2>, 2>::assemble_mass(
    const StokesStabilizedElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_mass(
    const StokesStabilizedElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::VectorX<double>&);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_mass(
    const StokesStabilizedElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::VectorX<double>&);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_mass(
    const StokesStabilizedElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::VectorX<double>&);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_mass(
    const StokesStabilizedElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::VectorX<double>&);
template void Assembler<THBSpline<double, 2>, 2>::assemble_mass(
    const StokesStabilizedElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::VectorX<double>&);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const NavierStokesElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_tangent(
    const NavierStokesElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const NavierStokesElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_tangent(
    const NavierStokesElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const NavierStokesElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const NavierStokesElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_tangent(
    const NavierStokesElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const NavierStokesElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_tangent(
    const NavierStokesElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const NavierStokesElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const NavierStokesElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_residual(
    const NavierStokesElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const NavierStokesElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_residual(
    const NavierStokesElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const NavierStokesElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const NavierStokesElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_residual(
    const NavierStokesElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const NavierStokesElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_residual(
    const NavierStokesElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const NavierStokesElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const NavierStokesStabilizedElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_tangent(
    const NavierStokesStabilizedElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const NavierStokesStabilizedElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_tangent(
    const NavierStokesStabilizedElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const NavierStokesStabilizedElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const NavierStokesStabilizedElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_tangent(
    const NavierStokesStabilizedElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const NavierStokesStabilizedElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_tangent(
    const NavierStokesStabilizedElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const NavierStokesStabilizedElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const NavierStokesStabilizedElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_residual(
    const NavierStokesStabilizedElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const NavierStokesStabilizedElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_residual(
    const NavierStokesStabilizedElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const NavierStokesStabilizedElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const NavierStokesStabilizedElement<TensorBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorBSpline<double, 3>, 3>::assemble_residual(
    const NavierStokesStabilizedElement<TensorBSpline<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const NavierStokesStabilizedElement<TensorNURBS<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 3>, 3>::assemble_residual(
    const NavierStokesStabilizedElement<TensorNURBS<double, 3>, 3>&,
    const QuadratureDomain<double, 3>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const NavierStokesStabilizedElement<THBSpline<double, 2>, 2>&,
    const QuadratureDomain<double, 2>&, const Eigen::MatrixX<double>&,
    const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const PenaltyCondition<TensorBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const PenaltyCondition<TensorNURBS<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const PenaltyCondition<THBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const PenaltyCondition<TensorBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const BoundaryProjection<double>&,
    int, const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const PenaltyCondition<TensorNURBS<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const BoundaryProjection<double>&,
    int, const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const PenaltyCondition<THBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const BoundaryProjection<double>&,
    int, const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const PenaltyCondition<TensorBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const PenaltyCondition<TensorNURBS<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const PenaltyCondition<THBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const PenaltyCondition<TensorBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const BoundaryProjection<double>&,
    int, const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const PenaltyCondition<TensorNURBS<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const BoundaryProjection<double>&,
    int, const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const PenaltyCondition<THBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const BoundaryProjection<double>&,
    int, const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const NitscheCondition<TensorBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const NitscheCondition<TensorNURBS<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const NitscheCondition<THBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const NitscheCondition<TensorBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const BoundaryProjection<double>&,
    int, const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const NitscheCondition<TensorNURBS<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const BoundaryProjection<double>&,
    int, const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const NitscheCondition<THBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const BoundaryProjection<double>&,
    int, const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const NitscheCondition<TensorBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const NitscheCondition<TensorNURBS<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const NitscheCondition<THBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const NitscheCondition<TensorBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const BoundaryProjection<double>&,
    int, const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const NitscheCondition<TensorNURBS<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const BoundaryProjection<double>&,
    int, const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const NitscheCondition<THBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const BoundaryProjection<double>&,
    int, const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const NeumannCondition<TensorBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const NeumannCondition<TensorNURBS<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const NeumannCondition<THBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const NeumannCondition<TensorBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const NeumannCondition<TensorNURBS<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const NeumannCondition<THBSpline<double, 2>, 2>&,
    const QuadratureBoundary<double, 2>&, const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const SkeletonNitscheCondition<TensorBSpline<double, 2>, 2>&,
    const QuadratureSkeleton<double, 2>&, const Eigen::VectorX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const SkeletonNitscheCondition<TensorNURBS<double, 2>, 2>&,
    const QuadratureSkeleton<double, 2>&, const Eigen::VectorX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const SkeletonNitscheCondition<THBSpline<double, 2>, 2>&,
    const QuadratureSkeleton<double, 2>&, const Eigen::VectorX<double>&,
    const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_tangent(
    const SkeletonNitscheCondition<TensorBSpline<double, 2>, 2>&,
    const QuadratureSkeleton<double, 2>&, const BoundaryProjection<double>&,
    int, const Eigen::VectorX<double>&, const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_tangent(
    const SkeletonNitscheCondition<TensorNURBS<double, 2>, 2>&,
    const QuadratureSkeleton<double, 2>&, const BoundaryProjection<double>&,
    int, const Eigen::VectorX<double>&, const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_tangent(
    const SkeletonNitscheCondition<THBSpline<double, 2>, 2>&,
    const QuadratureSkeleton<double, 2>&, const BoundaryProjection<double>&,
    int, const Eigen::VectorX<double>&, const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const SkeletonNitscheCondition<TensorBSpline<double, 2>, 2>&,
    const QuadratureSkeleton<double, 2>&, const Eigen::VectorX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const SkeletonNitscheCondition<TensorNURBS<double, 2>, 2>&,
    const QuadratureSkeleton<double, 2>&, const Eigen::VectorX<double>&,
    const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const SkeletonNitscheCondition<THBSpline<double, 2>, 2>&,
    const QuadratureSkeleton<double, 2>&, const Eigen::VectorX<double>&,
    const Eigen::VectorX<double>&, Vec);

template void Assembler<TensorBSpline<double, 2>, 2>::assemble_residual(
    const SkeletonNitscheCondition<TensorBSpline<double, 2>, 2>&,
    const QuadratureSkeleton<double, 2>&, const BoundaryProjection<double>&,
    int, const Eigen::VectorX<double>&, const Eigen::VectorX<double>&, Vec);
template void Assembler<TensorNURBS<double, 2>, 2>::assemble_residual(
    const SkeletonNitscheCondition<TensorNURBS<double, 2>, 2>&,
    const QuadratureSkeleton<double, 2>&, const BoundaryProjection<double>&,
    int, const Eigen::VectorX<double>&, const Eigen::VectorX<double>&, Vec);
template void Assembler<THBSpline<double, 2>, 2>::assemble_residual(
    const SkeletonNitscheCondition<THBSpline<double, 2>, 2>&,
    const QuadratureSkeleton<double, 2>&, const BoundaryProjection<double>&,
    int, const Eigen::VectorX<double>&, const Eigen::VectorX<double>&, Vec);

} // namespace iguana
