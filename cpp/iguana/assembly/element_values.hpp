/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANA_ASSEMBLY_ELEMENT_VALUES_HPP
#define IGUANA_ASSEMBLY_ELEMENT_VALUES_HPP

#include <array>
#include <concepts>
#include <cstddef>
#include <functional>
#include <optional>
#include <vector>

#include <Eigen/Core>

#include "iguana/basis/tensor_bspline.hpp"
#include "iguana/basis/thb_spline.hpp"
#include "iguana/fspace/mixed_function_space.hpp"
#include "iguana/geometry/boundary_projection.hpp"
#include "iguana/geometry/patch.hpp"

namespace iguana
{

/**
 * @brief Optional values of ElementValues, computed only when flagged
 *
 * The values, parametric gradients, tangents and measures are always
 * computed, as every integral needs the measure and the measure needs the
 * rest
 */
struct ValueFlags
{
    /// @brief Gradients in physical space, J^-T times the parametric ones,
    ///        which only a domain patch has
    bool physical_gradients = false;

    /// @brief Second derivatives in physical space, which only a domain patch
    ///        has, along with the physical gradients they need
    bool physical_hessians = false;
};

/**
 * @brief Values of the functions of one or several bases and of the map of
 *        a patch at points of one element at a time
 *
 * The functions are those of bases on the elements of the patch, which
 * maps the points, one basis for each field of a space. The map is
 * evaluated once for all of them, and when a basis is the patch's own, as
 * in isoparametric analysis, one evaluation of it gives both its functions
 * and the Jacobian J of the map. reinit() moves the values to an element
 * and fills them there, reusing the buffers of the previous element. The
 * rows of a field follow active_on_element() of its basis, so that the
 * k-th row pairs with the k-th degree of freedom a space of that basis
 * lists on the element
 *
 * @tparam Basis Basis of the patch and of the functions, TensorBSpline,
 *         TensorNURBS or THBSpline
 * @tparam n Dimension of the physical space of the patch
 */
template<typename Basis, std::size_t n>
class ElementValues
{
public:
    /// @brief Floating-point type of the basis
    using Scalar = typename Basis::Scalar;

    /// @brief Number of parametric directions
    static constexpr std::size_t dim = Basis::dimension;

    /**
     * @brief Constructs the values of the functions of a patch, filled by
     *        reinit()
     *
     * @param patch Patch whose functions are evaluated and which maps the
     *        points
     * @param flags Optional values to compute
     *
     * @throws std::invalid_argument If physical gradients or Hessians are
     *         flagged on a patch with fewer directions than its space, such
     *         as a shell
     *
     * @pre @p patch outlives the values, which keep a reference to it
     */
    ElementValues(const Patch<Basis, n>& patch, ValueFlags flags);

    /**
     * @brief Constructs the values of the functions of a basis on the
     *        elements of a patch, filled by reinit()
     *
     * @param patch Patch that maps the points
     * @param basis Basis whose functions are evaluated, of any degrees and
     *        continuities on the elements of the patch
     * @param flags Optional values to compute
     *
     * @throws std::invalid_argument If the basis does not have the elements
     *         of the patch, or if physical gradients or Hessians are flagged
     *         on a patch with fewer directions than its space
     *
     * @pre @p patch and @p basis outlive the values, which keep references
     *      to them
     */
    ElementValues(const Patch<Basis, n>& patch, const Basis& basis,
                  ValueFlags flags);

    /**
     * @brief Constructs the values of the functions of several bases on the
     *        elements of a patch, filled by reinit()
     *
     * @param patch Patch that maps the points
     * @param bases Bases whose functions are evaluated, one per field, each
     *        of any degrees and continuities on the elements of the patch
     * @param flags Optional values to compute, for every basis
     *
     * @throws std::invalid_argument If there is no basis, if a basis does
     *         not have the elements of the patch, or if physical gradients
     *         or Hessians are flagged on a patch with fewer directions than
     *         its space
     *
     * @pre @p patch and the bases outlive the values, which keep references
     *      to them
     */
    ElementValues(const Patch<Basis, n>& patch,
                  const std::vector<std::reference_wrapper<const Basis>>& bases,
                  ValueFlags flags);

    /**
     * @brief Constructs the values of the fields of a space on the elements
     *        of a patch, filled by reinit()
     *
     * On a space whose velocity the Piola transform maps, reinit() also
     * fills the mapped velocity functions and the pressure functions
     * divided by det J
     *
     * @param patch Patch that maps the points
     * @param space Space whose fields are evaluated, a basis each, in its
     *        order
     * @param flags Optional values to compute, for every field
     *
     * @throws std::invalid_argument If a field does not have the elements of
     *         the patch, if physical gradients or Hessians are flagged on a
     *         patch with fewer directions than its space, or if the space
     *         maps its velocity by Piola on such a patch
     *
     * @pre @p patch and the fields of @p space outlive the values, which
     *      keep references to them
     */
    ElementValues(const Patch<Basis, n>& patch,
                  const MixedFunctionSpace<Basis>& space, ValueFlags flags);

    /**
     * @brief Moves the values to an element and fills them at points of it
     *
     * The buffers are resized only when the number of points changes
     *
     * @param element Element index, in the numbering of the grid of the
     *        basis
     * @param points Points in parameter space, with size (num_points, dim)
     *
     * @pre @p element lies in the grid and every point lies inside it, or
     *      in a neighbouring element, where the values extend the
     *      polynomial of @p element. With physical gradients or Hessians
     *      flagged, J is also invertible at the points
     */
    void reinit(int element, const Eigen::MatrixX<Scalar>& points);

    /**
     * @brief Replaces the values of every field by their Taylor series from
     *        the points of the last reinit() along shifts, up to a total
     *        order
     *
     * This is how the shifted boundary method expands the functions of a
     * surrogate point towards the true boundary. On a space whose velocity
     * Piola maps, the mapped velocity and pressure functions follow, with
     * the map at the shifted points, where the series gives the fields. The
     * gradients, tangents, measures, physical gradients and Hessians, and
     * the gradients and divergences of a mapped velocity stay at the
     * points, where the surrogate boundary is measured
     *
     * @param shifts Shift of each point in parameter space, with size
     *        (num_points, dim)
     * @param order Highest total order of the derivatives kept
     *
     * @pre reinit() was called, @p shifts has one row per point of it, and
     *      @p order is non-negative. On a space whose velocity Piola maps,
     *      the map is affine or in closed form, so that the patch gives it
     *      at the shifted points
     */
    void shift(const Eigen::MatrixX<Scalar>& shifts, int order)
        requires std::same_as<Basis, TensorBSpline<Scalar, dim>>
                 || std::same_as<Basis, THBSpline<Scalar, dim>>;

    /**
     * @brief Adds to the values of every field a combination of their
     *        derivatives with weights per point, up to a total order, and
     *        keeps apart their combinations with further sets of weights
     *
     * This is how a shift rewritten with an equation takes the derivatives.
     * From the boundary, the combinations take them at the points of the
     * last reinit() moved by shifts, the closest points on the true
     * boundary. From the surrogate, they take them at the points themselves,
     * and the values become their Taylor series along the shifts first. A
     * trace that takes another field reads the further combinations, as the
     * velocity shifted with the Stokes equation takes the pressure gradient,
     * and reinit() drops them. The gradients, tangents, measures and
     * physical gradients and Hessians stay at the points
     *
     * @param shifts Shift of each point in parameter space, with size
     *        (num_points, dim)
     * @param weights Weight of each multi-index at each point, as
     *        TensorBSpline::combine_on_element() takes them
     * @param coupled Further sets of weights, each of the size of
     *        @p weights, whose combinations combination() gives
     * @param order Highest total order of the derivatives, and of the
     *        Taylor series
     * @param center Point the series expands about
     *
     * @pre reinit() was called, @p shifts, @p weights and every set of
     *      @p coupled have one row per point of it, @p order is
     *      non-negative, and the space does not map its velocity by Piola
     */
    void shift(const Eigen::MatrixX<Scalar>& shifts,
               const Eigen::MatrixX<Scalar>& weights,
               const std::vector<Eigen::MatrixX<Scalar>>& coupled, int order,
               ShiftCenter center)
        requires std::same_as<Basis, TensorBSpline<Scalar, dim>>
                 || std::same_as<Basis, THBSpline<Scalar, dim>>;

    /**
     * @brief Replaces the values of every field by their derivatives of an
     *        order across the knot lines of a direction, in physical space
     *
     *     D N_i = |J^-T e_k|^l ∂^l N_i / ∂ξ_k^l
     *     D Φ_i = J e_a D N_i / det J,   D div Φ_i = D ∂_a N_i / det J
     *     D ψ_i = D N_i / det J
     *
     * @details Across a knot line of multiplicity r of a basis of degree p,
     *          the derivatives of orders p − r + 1 to p jump, as a ghost
     *          penalty compares them. The scale |J^-T e_k| is the length of
     *          the physical gradient of the parameter ξ_k. With orthogonal
     *          parametric directions, as on a rectangle, D N_i is then the
     *          physical derivative of order l normal to the knot lines. On
     *          an affine map, or a smooth one such as that of a disk, so is
     *          its jump across a knot line where the derivatives of lower
     *          orders are continuous. It vanishes on a field of degree below
     *          l. On a space whose velocity Piola maps, the velocity
     *          functions Φ_i, of a function N_i of the field a, their
     *          divergences and the pressure functions ψ_i follow, with the
     *          map at the points. Their jumps vanish wherever the fields are
     *          one polynomial across the knot line, and those of the
     *          divergences and the pressure functions are physical where the
     *          lower derivatives are continuous. The gradients, tangents,
     *          measures and physical gradients and Hessians stay those of
     *          the last reinit()
     *
     * @param direction Direction across the knot lines
     * @param order Order l of the derivative
     *
     * @pre reinit() was called, @p direction lies in [0, dim), and @p order
     *      is non-negative
     */
    void differentiate(std::size_t direction, int order)
        requires std::same_as<Basis, TensorBSpline<Scalar, dim>>
                 || std::same_as<Basis, THBSpline<Scalar, dim>>;

    /**
     * @brief Replaces the values of every field by a derivative of its own
     *        orders along the directions, in physical space on a map whose
     *        Jacobian is diagonal
     *
     *     ∂^a / ∂x^a = Π_k J_kk^(−a_k) ∂^(a_k) / ∂ξ_k^(a_k)
     *
     * @details Derivatives of different fields and directions are then in
     *          the same physical units, so that they add up, as the terms of
     *          a divergence do. The gradients, tangents, measures and
     *          physical gradients and Hessians stay those of the last
     *          reinit()
     *
     * @param orders Orders of the derivative along the directions, one
     *        array per field
     *
     * @pre reinit() was called, @p orders has one entry per field, every
     *      order is non-negative, the Jacobian is diagonal at the points,
     *      and the space does not map its velocity by Piola
     */
    void differentiate(const std::vector<std::array<int, dim>>& orders)
        requires std::same_as<Basis, TensorBSpline<Scalar, dim>>
                 || std::same_as<Basis, THBSpline<Scalar, dim>>;

    /// @brief Number of fields, one per basis
    constexpr std::size_t num_fields() const noexcept
    { return fields_.size(); }

    /// @brief Number of further combinations the last shift() kept, none
    ///        after reinit()
    constexpr std::size_t num_combinations() const noexcept
    { return fields_.front().combinations.size(); }

    /**
     * @brief Combination of the derivatives of the active functions of a
     *        field with one further set of weights of the last shift(), of
     *        the size of values()
     *
     * @param field Field index, in the order of the bases
     * @param set Index of the set of weights
     *
     * @pre @p field lies in [0, num_fields()) and @p set in
     *      [0, num_combinations())
     */
    constexpr const Eigen::MatrixX<Scalar>& combination(std::size_t field,
                                                        std::size_t set) const
        noexcept
    { return fields_[field].combinations[set]; }

    /**
     * @brief Values of the active functions of a field, of size
     *        (num_active, num_points)
     *
     * @param field Field index, in the order of the bases
     *
     * @pre @p field lies in [0, num_fields())
     */
    constexpr const Eigen::MatrixX<Scalar>& values(std::size_t field = 0) const
        noexcept
    { return fields_[field].values; }

    /**
     * @brief Derivatives of the active functions of a field along each
     *        parametric direction, one matrix per direction of the size of
     *        values()
     *
     * @param field Field index, in the order of the bases
     *
     * @pre @p field lies in [0, num_fields())
     */
    constexpr const std::array<Eigen::MatrixX<Scalar>, dim>&
    gradients(std::size_t field = 0) const noexcept
    { return fields_[field].gradients; }

    /// @brief Derivatives of the map along each parametric direction, the
    ///        columns of J, one buffer of size (num_points, n) per direction
    constexpr const std::array<PointMatrix<Scalar, n>, dim>& tangents()
        const noexcept
    { return tangents_; }

    /**
     * @brief Measure of the patch at each point, the factor that turns a
     *        parametric weight into a physical one
     *
     * It is |det J| on a domain and sqrt(det(J^T J)) on a curve or surface.
     * At points of an embedded boundary it measures the patch, not the
     * boundary, whose weights need the boundary normals as well
     */
    constexpr const Eigen::VectorX<Scalar>& measures() const noexcept
    { return measures_; }

    /**
     * @brief Size h of the element at each point, the dim-th root of its
     *        measure in physical space as the map gives it there
     *
     * It is (measure x volume of the element in parameter space)^(1/dim),
     * the side of a cube of the same measure, as penalties scaled by the
     * element size need it
     */
    constexpr const Eigen::VectorX<Scalar>& sizes() const noexcept
    { return sizes_; }

    /**
     * @brief Gradients of the active functions of a field in physical
     *        space, one matrix per coordinate of the size of values()
     *
     * @param field Field index, in the order of the bases
     *
     * @pre Physical gradients or Hessians are flagged, which is not
     *      checked, and @p field lies in [0, num_fields())
     */
    constexpr const std::array<Eigen::MatrixX<Scalar>, n>&
    physical_gradients(std::size_t field = 0) const noexcept
        requires (dim == n)
    { return fields_[field].physical_gradients; }

    /**
     * @brief Second derivatives of the active functions of a field in
     *        physical space, one matrix per pair of coordinates of the size
     *        of values()
     *
     * @details The pure pairs come first, then the mixed ones in
     *          lexicographic order of their coordinates: xx, yy, xy in the
     *          plane, so that the Laplacian sums the first n
     *
     * @param field Field index, in the order of the bases
     *
     * @pre Physical Hessians are flagged, which is not checked, and
     *      @p field lies in [0, num_fields())
     */
    constexpr const std::array<Eigen::MatrixX<Scalar>, n * (n + 1) / 2>&
    physical_hessians(std::size_t field = 0) const noexcept
        requires (dim == n)
    { return fields_[field].physical_hessians; }

    /// @brief Whether the values are those of a space whose velocity the
    ///        Piola transform maps
    constexpr bool piola() const noexcept
    { return piola_; }

    /**
     * @brief A component of the velocity functions mapped by Piola, over
     *        the rows of the n velocity fields in their order, of size
     *        (num_velocity, num_points)
     *
     *     Φ_i = J e_a N_i / det J
     *
     * @details For N_i a function of the field a, so that the functions of
     *          every velocity field make up every component
     *
     * @param component Component c of the velocity
     *
     * @pre The values are those of a Piola space, and @p component lies in
     *      [0, n)
     */
    constexpr const Eigen::MatrixX<Scalar>& velocity_values(
        std::size_t component) const noexcept requires (dim == n)
    { return velocity_values_[component]; }

    /**
     * @brief A derivative in physical space of a component of the velocity
     *        functions mapped by Piola, of the size of velocity_values()
     *
     *     ∂Φ_ic / ∂x_m = Σ_b (J⁻¹)_bm (∂_b T_ca N_i + T_ca ∂_b N_i)
     *     T = J / det J,   ∂_b T = ∂_b J / det J − J ∂_b det J / det J²
     *
     * @details For N_i a function of the field a, with
     *          ∂_b det J = det J tr(J⁻¹ ∂_b J)
     *
     * @param component Component c of the velocity
     * @param direction Coordinate x_m
     *
     * @pre The values are those of a Piola space with physical gradients
     *      flagged, and both indices lie in [0, n)
     */
    constexpr const Eigen::MatrixX<Scalar>& velocity_gradients(
        std::size_t component, std::size_t direction) const noexcept
        requires (dim == n)
    { return velocity_gradients_[component][direction]; }

    /**
     * @brief Divergences of the velocity functions mapped by Piola, of the
     *        size of velocity_values()
     *
     *     div Φ_i = ∂_a N_i / det J
     *
     * @details For N_i a function of the field a. The identity of the Piola
     *          transform gives it exactly, to rounding, rather than the sum
     *          of the derivatives
     *
     * @pre The values are those of a Piola space
     */
    constexpr const Eigen::MatrixX<Scalar>& velocity_divergences() const
        noexcept requires (dim == n)
    { return velocity_divergences_; }

    /**
     * @brief Pressure functions of a space whose velocity Piola maps, those
     *        of its last field divided by det J, of size
     *        (num_pressure, num_points)
     *
     * @details The divergence of a velocity of a divergence-conforming
     *          space then lies in the pressure space on any map
     *
     * @pre The values are those of a Piola space
     */
    constexpr const Eigen::MatrixX<Scalar>& pressure_values() const noexcept
        requires (dim == n)
    { return pressure_values_; }

private:
    /// @brief Functions of one basis on the element and their derivatives
    struct Field
    {
        /// @brief Constructs the empty buffers of a basis, filled by
        ///        evaluate()
        explicit Field(const Basis& basis) : basis(basis)
        {
        }

        /// @brief Basis whose functions are evaluated
        const Basis& basis;

        /// @brief Functions of the basis active on the element
        Eigen::VectorXi actives;

        /// @brief Values of the active functions
        Eigen::MatrixX<Scalar> values;

        /// @brief Derivatives of the active functions along each direction
        std::array<Eigen::MatrixX<Scalar>, dim> gradients;

        /// @brief Second derivatives of the active functions along each pair
        ///        of directions, empty unless physical Hessians are flagged
        std::array<Eigen::MatrixX<Scalar>, dim * (dim + 1) / 2> hessians;

        /// @brief Gradients of the active functions in physical space,
        ///        empty unless flagged
        std::array<Eigen::MatrixX<Scalar>, n> physical_gradients;

        /// @brief Second derivatives of the active functions in physical
        ///        space, empty unless flagged
        std::array<Eigen::MatrixX<Scalar>, n * (n + 1) / 2>
            physical_hessians;

        /// @brief Combinations of the derivatives of the active functions
        ///        with further sets of weights, kept by shift()
        std::vector<Eigen::MatrixX<Scalar>> combinations;
    };

    /**
     * @brief Fills the values and parametric derivatives of a field at
     *        points of an element, with the second derivatives when
     *        second_derivatives() needs them
     *
     * @param field Field to fill
     * @param element Element index, in the numbering of the grid
     * @param points Points in parameter space, with size (num_points, dim)
     */
    void evaluate(Field& field, int element,
                  const Eigen::MatrixX<Scalar>& points);

    /// @brief Whether the second derivatives of the functions and of the map
    ///        are needed: for physical Hessians, or for the gradients of a
    ///        velocity mapped by Piola
    bool second_derivatives() const noexcept
    { return flags_.physical_hessians
             || (piola_ && flags_.physical_gradients); }

    /**
     * @brief Fills the velocity functions mapped by Piola and the pressure
     *        functions divided by det J, from the values of the fields and
     *        the Jacobian of the map given by its tangents
     *
     * @param tangents Tangents of the map at the points, one buffer of size
     *        (num_points, n) per direction
     */
    void map_values(const std::array<PointMatrix<Scalar, n>, dim>& tangents)
        requires (dim == n);

    /// @brief Fills the velocity functions mapped by Piola and the pressure
    ///        functions divided by det J, then the divergences and, when
    ///        flagged, the gradients of the velocity functions, from the
    ///        fields and the map at the points
    void map_velocity() requires (dim == n);

    /// @brief Patch that maps the points
    const Patch<Basis, n>& patch_;

    /// @brief Optional values to compute
    ValueFlags flags_;

    /// @brief Element of the last reinit(), in the numbering of the grid
    int element_ = 0;

    /// @brief Points of the element in parameter space
    Eigen::MatrixX<Scalar> points_;

    /// @brief Functions of each basis, in the order of the bases
    std::vector<Field> fields_;

    /// @brief First field whose basis is the patch's own, whose functions
    ///        then give the map as well
    std::optional<std::size_t> map_field_;

    /// @brief Functions of the patch, which give the map when no basis is
    ///        the patch's
    Field map_;

    /// @brief Derivatives of the map along each direction
    std::array<PointMatrix<Scalar, n>, dim> tangents_;

    /// @brief Second derivatives of the map along each pair of directions,
    ///        empty unless physical Hessians are flagged
    std::array<PointMatrix<Scalar, n>, dim * (dim + 1) / 2> second_tangents_;

    /// @brief Measure of the patch at each point
    Eigen::VectorX<Scalar> measures_;

    /// @brief Size of the element at each point
    Eigen::VectorX<Scalar> sizes_;

    /// @brief Whether the velocity is mapped by the Piola transform
    bool piola_ = false;

    /// @brief Components of the velocity functions mapped by Piola, empty
    ///        on other values
    std::array<Eigen::MatrixX<Scalar>, n> velocity_values_;

    /// @brief Derivatives of the components of the velocity functions
    ///        mapped by Piola, empty unless physical gradients are flagged
    std::array<std::array<Eigen::MatrixX<Scalar>, n>, n> velocity_gradients_;

    /// @brief Divergences of the velocity functions mapped by Piola
    Eigen::MatrixX<Scalar> velocity_divergences_;

    /// @brief Pressure functions divided by det J on a Piola space
    Eigen::MatrixX<Scalar> pressure_values_;
};

} // namespace iguana

#endif // IGUANA_ASSEMBLY_ELEMENT_VALUES_HPP
