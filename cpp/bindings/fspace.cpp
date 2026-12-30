/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <cstddef>
#include <functional>
#include <span>
#include <vector>

#include <Eigen/Core>
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "iguana/iguana.hpp"

namespace py = pybind11;

namespace iguana::bindings
{

namespace
{

using FunctionSpace2d = FunctionSpace<TensorBSpline<double, 2>>;
using FunctionSpace3d = FunctionSpace<TensorBSpline<double, 3>>;
using NURBSFunctionSpace2d = FunctionSpace<TensorNURBS<double, 2>>;
using MixedFunctionSpace2d = MixedFunctionSpace<TensorBSpline<double, 2>>;
using THBFunctionSpace2d = FunctionSpace<THBSpline<double, 2>>;
using THBMixedFunctionSpace2d = MixedFunctionSpace<THBSpline<double, 2>>;

/// @brief Number of degrees of freedom, read from the map of the space
template<typename Basis>
int num_dofs(const FunctionSpace<Basis>& space)
{
    return space.dof_map().num_dofs();
}

/// @brief Basis function of each degree of freedom, which ties it to a
///        control point of the patch
template<typename Basis>
Eigen::VectorXi functions(const FunctionSpace<Basis>& space)
{
    const DofMap& dof_map = space.dof_map();
    Eigen::VectorXi result(dof_map.num_dofs());
    Eigen::VectorXi actives;

    // The k-th degree of freedom of a covered cell belongs to its k-th
    // active function
    for (int element = 0; element < dof_map.num_elements(); ++element) {
        const std::span<const int> dofs = dof_map.dofs_on_element(element);

        if (dofs.empty())
            continue;

        space.basis().active_on_element(element, actives);
        result(dofs) = actives;
    }

    return result;
}

} // namespace

void fspace(py::module_& module)
{
    py::class_<FunctionSpace2d>(module, "FunctionSpace2d")
        .def(py::init<TensorBSpline<double, 2>,
                      const CellClassification<double, 2>&, int>(),
             py::arg("basis"), py::arg("classification"),
             py::arg("block_size") = 1)
        .def_property_readonly("block_size", &FunctionSpace2d::block_size)
        .def_property_readonly("num_dofs",
                               &num_dofs<TensorBSpline<double, 2>>)
        .def_property_readonly("functions",
                               &functions<TensorBSpline<double, 2>>);

    py::class_<FunctionSpace3d>(module, "FunctionSpace3d")
        .def(py::init<TensorBSpline<double, 3>,
                      const CellClassification<double, 3>&, int>(),
             py::arg("basis"), py::arg("classification"),
             py::arg("block_size") = 1)
        .def_property_readonly("block_size", &FunctionSpace3d::block_size)
        .def_property_readonly("num_dofs",
                               &num_dofs<TensorBSpline<double, 3>>)
        .def_property_readonly("functions",
                               &functions<TensorBSpline<double, 3>>);

    py::class_<NURBSFunctionSpace2d>(module, "NURBSFunctionSpace2d")
        .def(py::init<TensorNURBS<double, 2>,
                      const CellClassification<double, 2>&, int>(),
             py::arg("basis"), py::arg("classification"),
             py::arg("block_size") = 1)
        .def_property_readonly("block_size",
                               &NURBSFunctionSpace2d::block_size)
        .def_property_readonly("num_dofs",
                               &num_dofs<TensorNURBS<double, 2>>)
        .def_property_readonly("functions",
                               &functions<TensorNURBS<double, 2>>);

    // A mixed space keeps references to its fields, which Python keeps alive
    // with it
    py::class_<MixedFunctionSpace2d>(module, "MixedFunctionSpace2d")
        .def(py::init<
                 std::vector<std::reference_wrapper<const FunctionSpace2d>>,
                 bool>(),
             py::arg("fields"), py::arg("piola") = false,
             py::keep_alive<1, 2>())
        .def_property_readonly("num_fields",
                               &MixedFunctionSpace2d::num_fields)
        .def_property_readonly("piola", &MixedFunctionSpace2d::piola)
        .def_property_readonly("num_dofs", &MixedFunctionSpace2d::num_dofs)
        .def("offset", &MixedFunctionSpace2d::offset, py::arg("field"));

    py::class_<THBFunctionSpace2d>(module, "THBFunctionSpace2d")
        .def(py::init<THBSpline<double, 2>,
                      const CellClassification<double, 2>&, int>(),
             py::arg("basis"), py::arg("classification"),
             py::arg("block_size") = 1)
        .def_property_readonly("block_size",
                               &THBFunctionSpace2d::block_size)
        .def_property_readonly("num_dofs", &num_dofs<THBSpline<double, 2>>)
        .def_property_readonly("functions",
                               &functions<THBSpline<double, 2>>);

    py::class_<THBMixedFunctionSpace2d>(module, "THBMixedFunctionSpace2d")
        .def(py::init<std::vector<
                          std::reference_wrapper<const THBFunctionSpace2d>>,
                      bool>(),
             py::arg("fields"), py::arg("piola") = false,
             py::keep_alive<1, 2>())
        .def_property_readonly("num_fields",
                               &THBMixedFunctionSpace2d::num_fields)
        .def_property_readonly("piola", &THBMixedFunctionSpace2d::piola)
        .def_property_readonly("num_dofs",
                               &THBMixedFunctionSpace2d::num_dofs)
        .def("offset", &THBMixedFunctionSpace2d::offset, py::arg("field"));
}

} // namespace iguana::bindings
