/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANA_GEOMETRY_PATCH_HPP
#define IGUANA_GEOMETRY_PATCH_HPP

#include <array>
#include <concepts>
#include <cstddef>
#include <optional>

#include <Eigen/Core>

#include "iguana/basis/tensor_bspline.hpp"
#include "iguana/basis/tensor_nurbs.hpp"
#include "iguana/basis/thb_spline.hpp"
#include "iguana/geometry/mapping_disk.hpp"
#include "iguana/geometry/point_matrix.hpp"
#include "iguana/grid/hierarchical_grid.hpp"

namespace iguana
{

/**
 * @brief Spline patch, a map from the parameter box into physical space
 *
 * The patch pairs a basis with one control point per basis function, so that
 * a parameter maps to physical space. A physical space of more dimensions
 * than parametric directions makes the patch a curve or surface in it, such
 * as a shell, and one of as many a domain, such as a planar region. A planar
 * region may take its map in closed form instead, such as that of a disk,
 * its basis then giving the elements and the default space alone
 *
 * @tparam Basis Basis of the map, TensorBSpline, TensorNURBS or the
 *         hierarchical THBSpline
 * @tparam n Dimension of the physical space, at least the number of
 *         parametric directions
 */
template<typename Basis, std::size_t n>
class Patch
{
    static_assert(Basis::dimension <= n,
                  "Patch: "
                  "the physical space needs a dimension per parametric "
                  "direction");

public:
    /// @brief Floating-point type of the control points
    using Scalar = typename Basis::Scalar;

    /// @brief Number of parametric directions
    static constexpr std::size_t dim = Basis::dimension;

    /**
     * @brief Constructs the patch from a basis and its control points
     *
     * @param basis Tensor-product basis of the map
     * @param coefficients Control points, of size (num_functions,n), one row
     *        per basis function in the numbering of the basis
     *
     * @throws std::invalid_argument If the rows do not match the number of
     *         basis functions
     */
    Patch(Basis basis, PointMatrix<Scalar, n> coefficients);

    /**
     * @brief Constructs a planar patch mapped onto a disk in closed form,
     *        without control points
     *
     * @param basis Tensor-product basis on the unit parameter square, which
     *        gives the elements
     * @param disk Map of the parameter square onto the disk
     *
     * @throws std::invalid_argument If the parametric domain of the basis is
     *         not the unit square
     */
    Patch(Basis basis, MappingDisk<Scalar> disk)
        requires (dim == 2 && n == 2);

    /// @brief Basis of the patch, that of its map when it has control
    ///        points
    constexpr const Basis& basis() const noexcept
    { return basis_; }

    /// @brief Whether the map is given by control points rather than in
    ///        closed form
    constexpr bool has_control_points() const noexcept
    { return !disk_; }

    /// @brief Map of a disk in closed form, empty for a map given by control
    ///        points
    constexpr const std::optional<MappingDisk<Scalar>>& disk() const noexcept
    { return disk_; }

    /**
     * @brief Control points, of size (num_functions,n)
     *
     * @pre The patch has control points, and it outlives any reference
     *      taken to them, which a binding may expose without copying
     */
    constexpr const PointMatrix<Scalar, n>& coefficients() const noexcept
    { return coefficients_; }

    /**
     * @brief Positions in physical space of points of an element
     *
     * @param element Element index, in the numbering of the grid of the
     *        basis
     * @param points Parameters of the points, with size (num_points,dim)
     * @param positions Output buffer of size (num_points,n), resized if its
     *        shape changes
     *
     * @pre Every point lies inside the element
     */
    void position_on_element(int element,
                             const Eigen::MatrixX<Scalar>& points,
                             PointMatrix<Scalar, n>& positions) const;

    /**
     * @brief Tangents of the patch at points of an element, the columns of
     *        the Jacobian of the map
     *
     * @param element Element index, in the numbering of the grid of the
     *        basis
     * @param points Parameters of the points, with size (num_points,dim)
     * @param tangents Output with one buffer per direction, each of size
     *        (num_points,n), resized if its shape changes
     *
     * @pre Every point lies inside the element
     */
    void tangent_on_element(
        int element, const Eigen::MatrixX<Scalar>& points,
        std::array<PointMatrix<Scalar, n>, dim>& tangents) const;

    /**
     * @brief Second derivatives of the map at points of an element, along
     *        each pair of parametric directions, in the order of
     *        hess_on_element()
     *
     * @param element Element index, in the numbering of the grid of the
     *        basis
     * @param points Parameters of the points, with size (num_points,dim)
     * @param second_tangents Output with one buffer per pair, each of size
     *        (num_points,n), resized if its shape changes
     *
     * @pre Every point lies inside the element
     */
    void second_tangent_on_element(
        int element, const Eigen::MatrixX<Scalar>& points,
        std::array<PointMatrix<Scalar, n>, dim * (dim + 1) / 2>&
            second_tangents) const;

    /**
     * @brief Position of points of an element in physical space
     *
     * The positions are the control points of the active functions weighted
     * by the function values, so that the basis evaluation of the caller is
     * reused rather than repeated
     *
     * @param actives Functions that are non-zero on the element, as given by
     *        active_on_element()
     * @param values Their values at the points, of size
     *        (num_active,num_points), as given by eval_on_element()
     * @param positions Output buffer of size (num_points,n), resized if its
     *        shape changes
     *
     * @pre The patch has control points, and @p actives and @p values come
     *      from the same element. It is not checked
     */
    void position_on_element(const Eigen::VectorXi& actives,
                             const Eigen::MatrixX<Scalar>& values,
                             PointMatrix<Scalar, n>& positions) const;

    /**
     * @brief Tangents of the patch at points of an element, the derivatives
     *        of the map along each parametric direction
     *
     * They are the columns of the Jacobian of the map
     *
     * @param actives Functions that are non-zero on the element, as given by
     *        active_on_element()
     * @param gradients Their derivatives along each direction at the points,
     *        each of size (num_active,num_points), as given by
     *        grad_on_element()
     * @param tangents Output with one buffer per direction, each of size
     *        (num_points,n), resized if its shape changes
     *
     * @pre The patch has control points, and @p actives and @p gradients
     *      come from the same element. It is not checked
     */
    void tangent_on_element(
        const Eigen::VectorXi& actives,
        const std::array<Eigen::MatrixX<Scalar>, dim>& gradients,
        std::array<PointMatrix<Scalar, n>, dim>& tangents) const;

    /**
     * @brief Second derivatives of the map at points of an element, along
     *        each pair of parametric directions
     *
     * @details They are the curvature of the map, zero on an affine one, and
     *          follow the order of hess_on_element(): the pure pairs first,
     *          then the mixed ones in lexicographic order of their directions
     *
     * @param actives Functions that are non-zero on the element, as given by
     *        active_on_element()
     * @param hessians Their second derivatives along each pair of directions
     *        at the points, each of size (num_active,num_points), as given by
     *        hess_on_element()
     * @param second_tangents Output with one buffer per pair, each of size
     *        (num_points,n), resized if its shape changes
     *
     * @pre The patch has control points, and @p actives and @p hessians
     *      come from the same element. It is not checked
     */
    void second_tangent_on_element(
        const Eigen::VectorXi& actives,
        const std::array<Eigen::MatrixX<Scalar>, dim * (dim + 1) / 2>&
            hessians,
        std::array<PointMatrix<Scalar, n>, dim * (dim + 1) / 2>&
            second_tangents) const;

    /**
     * @brief Measure of the patch at points of an element, the factor that
     *        turns a parametric measure into a physical one
     *
     * It is |det J| when the patch has as many directions as its space, and
     * sqrt(det(J^T J)) otherwise: the length of the tangent along a curve
     * and the area its tangents span on a surface
     *
     * @param tangents Tangents at the points, one buffer of size
     *        (num_points,n) per direction, as given by tangent_on_element()
     * @param measures Output vector of size num_points, resized if its size
     *        changes
     */
    static void measure_on_element(
        const std::array<PointMatrix<Scalar, n>, dim>& tangents,
        Eigen::VectorX<Scalar>& measures);

    /**
     * @brief Measure of a boundary at points of an element, the factor that
     *        turns its weights in parameter space into physical ones
     *
     * A boundary with unit normal m and length or area element ds_xi in
     * parameter space has the element ds = sqrt(det G) |J G^-1 m| ds_xi in
     * physical space, by Nanson's formula written with the metric
     * G = J^T J. On a domain the factor reads |det J| |J^-T m|, on a surface
     * it measures the boundary curve along the surface, and on a curve it
     * is one at an end
     *
     * The points may lie anywhere in the element, as those of a boundary
     * embedded in the patch do: the normal m alone defines the boundary
     * through each point
     *
     * @param tangents Tangents at the points, one buffer of size
     *        (num_points,n) per direction, as given by tangent_on_element()
     * @param normals Unit normals of the boundary in parameter space, of
     *        size (num_points,dim), as a boundary quadrature gives them
     * @param measures Output factor of each point, resized if its size
     *        changes
     *
     * @pre The tangents are linearly independent at every point
     */
    static void boundary_measure_on_element(
        const std::array<PointMatrix<Scalar, n>, dim>& tangents,
        const Eigen::MatrixX<Scalar>& normals,
        Eigen::VectorX<Scalar>& measures);

    /**
     * @brief Unit normals in physical space of a boundary at points of an
     *        element, from its unit normals in parameter space
     *
     * By Nanson's formula with the metric G = J^T J, the physical normal
     * points along J G^-1 m. On a domain it is J^-T m normalized, on a
     * surface the co-normal, tangent to the surface and normal to the
     * boundary curve, and on a curve the tangent at an end. It keeps the
     * side m points to
     *
     * @param tangents Tangents at the points, one buffer of size
     *        (num_points,n) per direction, as given by tangent_on_element()
     * @param normals Unit normals of the boundary in parameter space, of
     *        size (num_points,dim), as a boundary quadrature gives them
     * @param physical_normals Output unit normals in physical space, of size
     *        (num_points,n), resized if its shape changes
     *
     * @pre The tangents are linearly independent at every point
     */
    static void physical_normal_on_element(
        const std::array<PointMatrix<Scalar, n>, dim>& tangents,
        const Eigen::MatrixX<Scalar>& normals,
        PointMatrix<Scalar, n>& physical_normals);

    /**
     * @brief Gradients in physical space of the active functions at points
     *        of an element, from their parametric gradients
     *
     * By the chain rule, the physical gradient is J^-T times the parametric
     * one, so that the gradients of all active functions at a point share
     * one inverse
     *
     * @param tangents Tangents at the points, one buffer of size
     *        (num_points,n) per direction, as given by tangent_on_element()
     * @param gradients Derivatives of the active functions along each
     *        direction, each of size (num_active,num_points), as given by
     *        grad_on_element()
     * @param physical_gradients Output with one matrix per coordinate of the
     *        space, each of the size of the gradients, resized when necessary
     *
     * @pre J is invertible at every point
     */
    static void physical_grad_on_element(
        const std::array<PointMatrix<Scalar, n>, dim>& tangents,
        const std::array<Eigen::MatrixX<Scalar>, dim>& gradients,
        std::array<Eigen::MatrixX<Scalar>, n>& physical_gradients)
        requires (dim == n);

    /**
     * @brief Second derivatives in physical space of the active functions at
     *        points of an element, from their parametric ones
     *
     *     ∂²N/∂x_i∂x_j = Σ_ab (J⁻¹)_ai (J⁻¹)_bj (∂²N/∂ξ_a∂ξ_b
     *                    − Σ_k ∂N/∂x_k ∂²x_k/∂ξ_a∂ξ_b)
     *
     * @details The second term, the curvature of the map seen through the
     *          physical gradients, vanishes on an affine map. The pairs of
     *          coordinates follow the order of hess_on_element()
     *
     * @param tangents Tangents at the points, one buffer of size
     *        (num_points,n) per direction, as given by tangent_on_element()
     * @param second_tangents Second derivatives of the map at the points,
     *        as given by second_tangent_on_element()
     * @param physical_gradients Gradients in physical space of the active
     *        functions, as given by physical_grad_on_element()
     * @param hessians Second derivatives of the active functions along each
     *        pair of directions, each of size (num_active,num_points), as
     *        given by hess_on_element()
     * @param physical_hessians Output with one matrix per pair of
     *        coordinates, each of the size of the Hessians, resized when
     *        necessary
     *
     * @pre J is invertible at every point
     */
    static void physical_hess_on_element(
        const std::array<PointMatrix<Scalar, n>, dim>& tangents,
        const std::array<PointMatrix<Scalar, n>, dim * (dim + 1) / 2>&
            second_tangents,
        const std::array<Eigen::MatrixX<Scalar>, n>& physical_gradients,
        const std::array<Eigen::MatrixX<Scalar>, dim * (dim + 1) / 2>&
            hessians,
        std::array<Eigen::MatrixX<Scalar>, n * (n + 1) / 2>&
            physical_hessians) requires (dim == n);

    /**
     * @brief Whether the map is affine, x = a + A xi, decided on
     *        construction
     *
     * B-splines reproduce the identity with their Greville abscissae, so the
     * map is affine exactly when each control point is the affine image of
     * its Greville point and, for NURBS, the weights are equal. The map of a
     * disk is not affine
     */
    constexpr bool is_affine() const noexcept
    { return affine_; }

    /// @brief Offset a of the map if it is affine, zero otherwise
    constexpr const Eigen::Vector<Scalar, n>& offset() const noexcept
    { return offset_; }

    /// @brief Linear part A of the map if it is affine, one column per
    ///        direction, zero otherwise
    constexpr const Eigen::Matrix<Scalar, n, dim>& linear_part() const
        noexcept
    { return linear_; }

    /**
     * @brief Parameters of points in physical space, by inverting the map
     *
     * Affine maps, such as an axis-aligned, rotated or sheared rectangle or
     * box, and the map of a disk are inverted, in closed form. Points
     * outside the patch get parameters outside its box
     *
     * @param points Points in physical space, one per row
     * @param parameters Output buffer of size (num_points,dim), one row of
     *        parameters per point, resized if its shape changes
     *
     * @throws std::invalid_argument If the map is neither affine nor that
     *         of a disk
     *
     * @pre The map is invertible, as that of any patch that is not
     *      collapsed
     */
    void invert_points(const PointMatrix<Scalar, n>& points,
                       PointMatrix<Scalar, dim>& parameters) const
        requires (dim == n);

    /**
     * @brief Positions in physical space of points of the parameter box, by
     *        the map, the inverse of invert_points()
     *
     * Each point is mapped on the element holding it, as
     * position_on_element() maps the points of one element
     *
     * @param parameters Parameters of the points, one row per point
     * @param positions Output buffer of size (num_points,n), one row per
     *        point, resized if its shape changes
     *
     * @throws std::invalid_argument If a point lies outside the parameter
     *         box
     */
    void map_points(const PointMatrix<Scalar, dim>& parameters,
                    PointMatrix<Scalar, n>& positions) const
        requires (dim == n);

private:
    /// @brief Basis of the map
    Basis basis_;

    /// @brief Control points, one row per basis function, none for a map
    ///        in closed form
    PointMatrix<Scalar, n> coefficients_;

    /// @brief Map of a disk, for a planar patch without control points
    std::optional<MappingDisk<Scalar>> disk_;

    /// @brief Whether the map is affine
    bool affine_;

    /// @brief Offset a of the map if it is affine, zero otherwise
    Eigen::Vector<Scalar, n> offset_;

    /// @brief Linear part A of the map if it is affine, one column per
    ///        direction, zero otherwise
    Eigen::Matrix<Scalar, n, dim> linear_;
};

/**
 * @brief Patch of a tensor-product B-spline refined on a hierarchical grid,
 *        the same map on the truncated hierarchical basis of its degrees
 *
 * The truncated hierarchical functions preserve the coefficients of a
 * spline of the coarse space: the control point of a function of the
 * refined basis is the control point of the map refined to its level
 *
 * @param patch Patch to refine
 * @param grid Hierarchical grid whose coarse level has the elements of the
 *        patch
 * @return Patch on the hierarchical basis of the degrees of @p patch
 *
 * @throws std::invalid_argument If the patch has no control points, or if
 *         the coarse knot vectors of the grid are not those of the patch
 */
template<std::floating_point T, std::size_t d, std::size_t n>
Patch<THBSpline<T, d>, n> refine(const Patch<TensorBSpline<T, d>, n>& patch,
                                 HierarchicalGrid<T, d> grid);

} // namespace iguana

#endif // IGUANA_GEOMETRY_PATCH_HPP
