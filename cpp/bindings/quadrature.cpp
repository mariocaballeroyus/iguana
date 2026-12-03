/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <Eigen/LU>
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "iguana/iguana.hpp"
#include "iguana/utils/multi_index.hpp"

namespace py = pybind11;

namespace iguana::bindings
{

namespace
{

using QuadratureDomain2d = QuadratureDomain<double, 2>;
using QuadratureDomain3d = QuadratureDomain<double, 3>;
using QuadratureBoundary2d = QuadratureBoundary<double, 2>;
using QuadratureSkeleton2d = QuadratureSkeleton<double, 2>;
using PlanarPatch = Patch<TensorBSpline<double, 2>, 2>;
using THBPlanarPatch = Patch<THBSpline<double, 2>, 2>;

/// @brief Fills the cells of one type with a Gauss-Legendre rule, which
///        Python never handles itself
template<std::size_t d>
void fill_gauss_legendre(QuadratureDomain<double, d>& quadrature,
                         const HierarchicalGrid<double, d>& grid,
                         const CellClassification<double, d>& classification,
                         CellType cell_type,
                         const std::array<int, d>& num_points)
{
    quadrature.fill(grid, classification, cell_type,
                    GaussLegendre<double, d>(num_points));
}

/// @brief Fills the cells of one type with rules fitted to a domain, closed
///        by facets in parameter space: segments with the domain on their
///        left, or triangles counterclockwise seen from outside
template<std::size_t d>
void fill_moment_fitting(QuadratureDomain<double, d>& quadrature,
                         const HierarchicalGrid<double, d>& grid,
                         const CellClassification<double, d>& classification,
                         CellType cell_type, const Eigen::MatrixXd& vertices,
                         const Eigen::MatrixXi& facets, int order)
{
    quadrature.fill(grid, classification, cell_type,
                    MomentFitting<double, d>(vertices, facets, order));
}

/**
 * @brief Walks the elements a quadrature holds, giving each the element of
 *        the patch holding it and the range of its points
 *
 * Every element of the grid lies inside an element of the patch, the one
 * holding the parameters at which it starts, whose functions map its
 * points. The visit receives the first active function of that element of
 * the patch in each direction, its index, and the first point and the
 * number of points of the element of the grid
 *
 * @throws std::invalid_argument If the coarse level of the grid does not
 *         have the knots of the patch, or if an element of the quadrature
 *         lies outside the grid
 */
template<typename Basis, std::size_t n, typename Visit>
void walk_held_elements(
    const QuadratureDomain<double, Basis::dimension>& quadrature,
    const Patch<Basis, n>& patch,
    const HierarchicalGrid<double, Basis::dimension>& grid, Visit&& visit)
{
    constexpr std::size_t d = Basis::dimension;
    const Basis& basis = patch.basis();

    for (std::size_t direction = 0; direction < d; ++direction) {
        const KnotVector<double>& coarse = grid.level(0).knots(direction);
        const KnotVector<double>& knots = basis.grid().knots(direction);

        if (coarse.degree() != knots.degree() ||
            coarse.values() != knots.values())
            throw std::invalid_argument("QuadratureDomain: "
                                        "the grid must lie on the knots of "
                                        "the patch");
    }

    const Eigen::VectorXi& offsets = quadrature.offsets();

    // Position of each element among the held ones, or -1 if not held
    std::vector<int> held(grid.num_elements(), -1);

    for (int position = 0; position < quadrature.num_elements(); ++position) {
        const int element = quadrature.elements()(position);

        if (element < 0 || element >= grid.num_elements())
            throw std::invalid_argument("QuadratureDomain: "
                                        "the elements must lie in the grid");

        held[element] = position;
    }

    for (int element = 0; element < grid.num_elements(); ++element) {
        const int position = held[element];

        if (position < 0)
            continue;

        // The element of the patch holding it, with the first direction
        // running fastest
        const std::array<double, d> start = grid.element_start(element);
        std::array<int, d> first_active{};
        int coarse_element = 0;
        int stride = 1;

        for (std::size_t direction = 0; direction < d; ++direction) {
            const KnotVector<double>& knots = basis.grid().knots(direction);
            const int axis_element =
                element_holding(knots, start[direction]);

            first_active[direction] =
                knots.element_span(axis_element) - knots.degree();
            coarse_element += axis_element * stride;
            stride *= knots.num_elements();
        }

        const int first = offsets(position);
        const int count = offsets(position + 1) - first;

        visit(first_active, coarse_element, first, count);
    }
}

/**
 * @brief Positions of the points in physical space, the only form Python
 *        needs, as it draws them
 *
 * @throws std::invalid_argument As walk_held_elements() does
 */
template<typename Basis, std::size_t n>
PointMatrix<double, n> positions(
    const QuadratureDomain<double, Basis::dimension>& quadrature,
    const Patch<Basis, n>& patch,
    const HierarchicalGrid<double, Basis::dimension>& grid)
{
    constexpr std::size_t d = Basis::dimension;
    PointMatrix<double, n> result(quadrature.num_points(), n);

    // Buffers reused over the elements
    Eigen::MatrixXd parameters;
    Eigen::MatrixXd values;
    Eigen::VectorXi actives;
    PointMatrix<double, n> element_positions;

    walk_held_elements(
        quadrature, patch, grid,
        [&](const std::array<int, d>& first_active, int element, int first,
            int count) {
            parameters = quadrature.points().middleRows(first, count);
            patch.basis().eval_on_element(first_active, parameters, values);
            patch.basis().active_on_element(element, actives);
            patch.position_on_element(actives, values, element_positions);

            result.middleRows(first, count) = element_positions;
        });

    return result;
}

/**
 * @brief Weights of the points in physical space, each parametric weight
 *        times the measure of the patch at its point
 *
 * @throws std::invalid_argument As walk_held_elements() does
 */
template<typename Basis, std::size_t n>
Eigen::VectorXd physical_weights(
    const QuadratureDomain<double, Basis::dimension>& quadrature,
    const Patch<Basis, n>& patch,
    const HierarchicalGrid<double, Basis::dimension>& grid)
{
    constexpr std::size_t d = Basis::dimension;
    Eigen::VectorXd result = quadrature.weights();

    // Buffers reused over the elements
    Eigen::MatrixXd parameters;
    Eigen::MatrixXd values;
    Eigen::VectorXi actives;
    Eigen::VectorXd measures;
    std::array<Eigen::MatrixXd, d> gradients;
    std::array<PointMatrix<double, n>, d> tangents;

    walk_held_elements(
        quadrature, patch, grid,
        [&](const std::array<int, d>& first_active, int element, int first,
            int count) {
            parameters = quadrature.points().middleRows(first, count);
            patch.basis().grad_on_element(first_active, parameters, values,
                                          gradients);
            patch.basis().active_on_element(element, actives);
            patch.tangent_on_element(actives, gradients, tangents);
            Patch<Basis, n>::measure_on_element(tangents, measures);

            result.segment(first, count).array() *= measures.array();
        });

    return result;
}

/**
 * @brief Walks the elements a quadrature holds on a hierarchical patch,
 *        giving each its index and the range of its points
 *
 * The elements of the grid are those of the patch, whose basis evaluates
 * on each of them directly
 *
 * @throws std::invalid_argument If the grid does not have the elements of
 *         the patch, or if an element of the quadrature lies outside it
 */
template<typename Visit>
void walk_active_elements(const QuadratureDomain2d& quadrature,
                          const THBPlanarPatch& patch,
                          const HierarchicalGrid<double, 2>& grid,
                          Visit&& visit)
{
    if (!same_elements(grid, patch.basis().grid()))
        throw std::invalid_argument("QuadratureDomain: "
                                    "the grid must have the elements of the "
                                    "patch");

    const Eigen::VectorXi& offsets = quadrature.offsets();

    for (int position = 0; position < quadrature.num_elements(); ++position) {
        const int element = quadrature.elements()(position);

        if (element < 0 || element >= grid.num_elements())
            throw std::invalid_argument("QuadratureDomain: "
                                        "the elements must lie in the grid");

        const int first = offsets(position);
        const int count = offsets(position + 1) - first;

        visit(element, first, count);
    }
}

/**
 * @brief Positions of the points in the plane of a hierarchical patch
 *
 * @throws std::invalid_argument As walk_active_elements() does
 */
PointMatrix<double, 2> thb_positions(const QuadratureDomain2d& quadrature,
                                     const THBPlanarPatch& patch,
                                     const HierarchicalGrid<double, 2>& grid)
{
    PointMatrix<double, 2> result(quadrature.num_points(), 2);

    // Buffers reused over the elements
    Eigen::MatrixXd parameters;
    Eigen::MatrixXd values;
    Eigen::VectorXi actives;
    PointMatrix<double, 2> element_positions;

    walk_active_elements(
        quadrature, patch, grid, [&](int element, int first, int count) {
            parameters = quadrature.points().middleRows(first, count);
            patch.basis().eval_on_element(element, parameters, values);
            patch.basis().active_on_element(element, actives);
            patch.position_on_element(actives, values, element_positions);

            result.middleRows(first, count) = element_positions;
        });

    return result;
}

/**
 * @brief Weights of the points in the plane of a hierarchical patch, each
 *        parametric weight times the measure of the patch at its point
 *
 * @throws std::invalid_argument As walk_active_elements() does
 */
Eigen::VectorXd thb_physical_weights(const QuadratureDomain2d& quadrature,
                                     const THBPlanarPatch& patch,
                                     const HierarchicalGrid<double, 2>& grid)
{
    Eigen::VectorXd result = quadrature.weights();

    // Buffers reused over the elements
    Eigen::MatrixXd parameters;
    Eigen::MatrixXd values;
    Eigen::VectorXi actives;
    Eigen::VectorXd measures;
    std::array<Eigen::MatrixXd, 2> gradients;
    std::array<PointMatrix<double, 2>, 2> tangents;

    walk_active_elements(
        quadrature, patch, grid, [&](int element, int first, int count) {
            parameters = quadrature.points().middleRows(first, count);
            patch.basis().grad_on_element(element, parameters, values,
                                          gradients);
            patch.basis().active_on_element(element, actives);
            patch.tangent_on_element(actives, gradients, tangents);
            THBPlanarPatch::measure_on_element(tangents, measures);

            result.segment(first, count).array() *= measures.array();
        });

    return result;
}

/// @brief Places a Gauss-Legendre rule on every piece of an embedded
///        boundary, a rule Python never handles itself
QuadratureBoundary2d boundary_gauss_legendre(
    const EmbeddedBoundary<double, 2>& boundary, int num_points)
{
    return {boundary, GaussLegendre<double, 1>(num_points)};
}

/// @brief Places a Gauss-Legendre rule on every face of a surrogate
///        boundary, a rule Python never handles itself
QuadratureBoundary2d surrogate_gauss_legendre(
    const SurrogateBoundary<double, 2>& boundary, int num_points)
{
    return {boundary, GaussLegendre<double, 1>(num_points)};
}

/// @brief Places a Gauss-Legendre rule on every face of a list of interior
///        faces of the grid of a patch, the active elements of a refined
///        patch, a rule Python never handles itself
template<typename Basis>
QuadratureSkeleton2d skeleton_gauss_legendre(const Patch<Basis, 2>& patch,
                                             const std::vector<int>& faces,
                                             int num_points)
{
    return {patch.basis().grid(), faces, GaussLegendre<double, 1>(num_points)};
}

/**
 * @brief Walks the elements a boundary quadrature holds, those of the grid
 *        of a patch, the active ones of a hierarchical grid, giving each
 *        its index, and its first point and number of points
 *
 * @throws std::invalid_argument If an element of the quadrature lies
 *         outside the grid of the patch
 *
 * @pre The boundary of the quadrature was divided over the grid of the
 *      patch
 */
template<typename Basis, typename Visit>
void walk_held_elements(const QuadratureBoundary2d& quadrature,
                        const Patch<Basis, 2>& patch, Visit&& visit)
{
    const int num_elements = patch.basis().grid().num_elements();
    const Eigen::VectorXi& offsets = quadrature.offsets();

    for (int position = 0; position < quadrature.num_elements(); ++position) {
        const int element = quadrature.elements()(position);

        if (element < 0 || element >= num_elements)
            throw std::invalid_argument("QuadratureBoundary: "
                                        "the elements must lie in the grid "
                                        "of the patch");

        const int first = offsets(position);
        const int count = offsets(position + 1) - first;

        visit(element, first, count);
    }
}

/**
 * @brief Positions of the points of a boundary quadrature in the plane
 *
 * @throws std::invalid_argument As walk_held_elements() does
 */
template<typename Basis>
PointMatrix<double, 2> boundary_positions(
    const QuadratureBoundary2d& quadrature, const Patch<Basis, 2>& patch)
{
    PointMatrix<double, 2> result(quadrature.num_points(), 2);

    // Buffers reused over the elements
    Eigen::MatrixXd parameters;
    Eigen::MatrixXd values;
    Eigen::VectorXi actives;
    PointMatrix<double, 2> element_positions;

    walk_held_elements(
        quadrature, patch,
        [&](int element, int first, int count) {
            parameters = quadrature.points().middleRows(first, count);
            patch.basis().eval_on_element(element, parameters, values);
            patch.basis().active_on_element(element, actives);
            patch.position_on_element(actives, values, element_positions);

            result.middleRows(first, count) = element_positions;
        });

    return result;
}

/**
 * @brief Weights of the points of a boundary quadrature in the plane, their
 *        weights in parameter space times the measure of the boundary
 *
 * @throws std::invalid_argument As walk_held_elements() does
 */
template<typename Basis>
Eigen::VectorXd physical_boundary_weights(
    const QuadratureBoundary2d& quadrature, const Patch<Basis, 2>& patch)
{
    Eigen::VectorXd result(quadrature.num_points());

    // Buffers reused over the elements
    Eigen::MatrixXd parameters;
    Eigen::MatrixXd normals;
    Eigen::MatrixXd values;
    Eigen::VectorXi actives;
    Eigen::VectorXd measures;
    std::array<Eigen::MatrixXd, 2> gradients;
    std::array<PointMatrix<double, 2>, 2> tangents;

    walk_held_elements(
        quadrature, patch,
        [&](int element, int first, int count) {
            parameters = quadrature.points().middleRows(first, count);
            normals = quadrature.normals().middleRows(first, count);
            patch.basis().grad_on_element(element, parameters, values,
                                          gradients);
            patch.basis().active_on_element(element, actives);
            patch.tangent_on_element(actives, gradients, tangents);
            Patch<Basis, 2>::boundary_measure_on_element(tangents, normals,
                                                         measures);

            result.segment(first, count) =
                quadrature.weights().segment(first, count).cwiseProduct(
                    measures);
        });

    return result;
}

/**
 * @brief Unit normals of the points of a boundary quadrature in the plane,
 *        pointing out of the domain
 *
 * @throws std::invalid_argument As walk_held_elements() does
 */
template<typename Basis>
PointMatrix<double, 2> physical_boundary_normals(
    const QuadratureBoundary2d& quadrature, const Patch<Basis, 2>& patch)
{
    PointMatrix<double, 2> result(quadrature.num_points(), 2);

    // Buffers reused over the elements
    Eigen::MatrixXd parameters;
    Eigen::MatrixXd normals;
    Eigen::MatrixXd values;
    Eigen::VectorXi actives;
    std::array<Eigen::MatrixXd, 2> gradients;
    std::array<PointMatrix<double, 2>, 2> tangents;
    PointMatrix<double, 2> physical_normals;

    walk_held_elements(
        quadrature, patch,
        [&](int element, int first, int count) {
            parameters = quadrature.points().middleRows(first, count);
            normals = quadrature.normals().middleRows(first, count);
            patch.basis().grad_on_element(element, parameters, values,
                                          gradients);
            patch.basis().active_on_element(element, actives);
            patch.tangent_on_element(actives, gradients, tangents);
            Patch<Basis, 2>::physical_normal_on_element(tangents, normals,
                                                        physical_normals);

            result.middleRows(first, count) = physical_normals;
        });

    return result;
}

} // namespace

void quadrature(py::module_& module)
{
    // The weights are copied, as filling reallocates them
    constexpr py::return_value_policy copy = py::return_value_policy::copy;

    py::class_<QuadratureDomain2d>(module, "QuadratureDomain2d")
        .def(py::init<>())
        .def("fill_gauss_legendre", &fill_gauss_legendre<2>,
             py::arg("grid"), py::arg("classification"),
             py::arg("cell_type"), py::arg("num_points"))
        .def("fill_moment_fitting", &fill_moment_fitting<2>,
             py::arg("grid"), py::arg("classification"),
             py::arg("cell_type"), py::arg("vertices"), py::arg("facets"),
             py::arg("order"))
        .def_property_readonly("num_elements",
                               &QuadratureDomain2d::num_elements)
        .def_property_readonly("num_points", &QuadratureDomain2d::num_points)
        .def_property_readonly("weights", &QuadratureDomain2d::weights, copy)
        .def("positions", &positions<TensorBSpline<double, 2>, 2>,
             py::arg("patch"), py::arg("grid"))
        .def("positions", &positions<TensorBSpline<double, 2>, 3>,
             py::arg("patch"), py::arg("grid"))
        .def("positions", &positions<TensorNURBS<double, 2>, 3>,
             py::arg("patch"), py::arg("grid"))
        .def("positions", &thb_positions, py::arg("patch"), py::arg("grid"))
        .def("physical_weights", &physical_weights<TensorBSpline<double, 2>, 2>,
             py::arg("patch"), py::arg("grid"))
        .def("physical_weights", &physical_weights<TensorBSpline<double, 2>, 3>,
             py::arg("patch"), py::arg("grid"))
        .def("physical_weights", &physical_weights<TensorNURBS<double, 2>, 3>,
             py::arg("patch"), py::arg("grid"))
        .def("physical_weights", &thb_physical_weights, py::arg("patch"),
             py::arg("grid"));

    py::class_<QuadratureDomain3d>(module, "QuadratureDomain3d")
        .def(py::init<>())
        .def("fill_gauss_legendre", &fill_gauss_legendre<3>,
             py::arg("grid"), py::arg("classification"),
             py::arg("cell_type"), py::arg("num_points"))
        .def("fill_moment_fitting", &fill_moment_fitting<3>,
             py::arg("grid"), py::arg("classification"),
             py::arg("cell_type"), py::arg("vertices"), py::arg("facets"),
             py::arg("order"))
        .def_property_readonly("num_elements",
                               &QuadratureDomain3d::num_elements)
        .def_property_readonly("num_points", &QuadratureDomain3d::num_points)
        .def_property_readonly("weights", &QuadratureDomain3d::weights, copy)
        .def("positions", &positions<TensorBSpline<double, 3>, 3>,
             py::arg("patch"), py::arg("grid"))
        .def("physical_weights", &physical_weights<TensorBSpline<double, 3>, 3>,
             py::arg("patch"), py::arg("grid"));

    py::class_<QuadratureBoundary2d>(module, "QuadratureBoundary2d")
        .def(py::init(&boundary_gauss_legendre), py::arg("boundary"),
             py::arg("num_points"))
        .def(py::init(&surrogate_gauss_legendre), py::arg("boundary"),
             py::arg("num_points"))
        .def_property_readonly("num_elements",
                               &QuadratureBoundary2d::num_elements)
        .def_property_readonly("num_points", &QuadratureBoundary2d::num_points)
        .def_property_readonly("faces", &QuadratureBoundary2d::faces)
        .def_property_readonly("points", &QuadratureBoundary2d::points)
        .def_property_readonly("parameters",
                               &QuadratureBoundary2d::parameters)
        .def("positions", &boundary_positions<TensorBSpline<double, 2>>,
             py::arg("patch"))
        .def("positions", &boundary_positions<THBSpline<double, 2>>,
             py::arg("patch"))
        .def("physical_weights",
             &physical_boundary_weights<TensorBSpline<double, 2>>,
             py::arg("patch"))
        .def("physical_weights",
             &physical_boundary_weights<THBSpline<double, 2>>,
             py::arg("patch"))
        .def("physical_normals",
             &physical_boundary_normals<TensorBSpline<double, 2>>,
             py::arg("patch"))
        .def("physical_normals",
             &physical_boundary_normals<THBSpline<double, 2>>,
             py::arg("patch"));

    py::class_<QuadratureSkeleton2d>(module, "QuadratureSkeleton2d")
        .def(py::init(&skeleton_gauss_legendre<TensorBSpline<double, 2>>),
             py::arg("patch"), py::arg("faces"), py::arg("num_points"))
        .def(py::init(&skeleton_gauss_legendre<THBSpline<double, 2>>),
             py::arg("patch"), py::arg("faces"), py::arg("num_points"))
        .def_property_readonly("num_faces", &QuadratureSkeleton2d::num_faces)
        .def_property_readonly("num_points",
                               &QuadratureSkeleton2d::num_points)
        .def_property_readonly("points", &QuadratureSkeleton2d::points);
}

} // namespace iguana::bindings
