/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "quadrature_boundary.hpp"

#include <array>
#include <optional>
#include <vector>

#include <Eigen/LU>

#include "iguana/geometry/boundary.hpp"
#include "iguana/geometry/mapping_disk.hpp"
#include "iguana/geometry/patch.hpp"
#include "iguana/quadrature/box_rule.hpp"

namespace iguana
{

namespace
{

/**
 * @brief Points of a curve in the plane of the map of a disk and their
 *        tangents, pulled back into its parameter square point by point
 *
 *     ξ = F⁻¹(x),   τ̂ = J(ξ)⁻¹ x'
 */
template<std::floating_point T>
void pull_back(const MappingDisk<T>& disk, PointMatrix<T, 2>& positions,
               PointMatrix<T, 2>& tangents)
{
    PointMatrix<T, 2> parameters;
    disk.invert(positions, parameters);

    std::array<PointMatrix<T, 2>, 2> columns;
    disk.tangents(parameters, columns);

    for (Eigen::Index point = 0; point < positions.rows(); ++point) {
        Eigen::Matrix2<T> jacobian;
        jacobian << columns[0].row(point).transpose(),
            columns[1].row(point).transpose();

        tangents.row(point) =
            jacobian.inverse() * tangents.row(point).transpose();
    }

    positions = parameters;
}

} // namespace

template<std::floating_point T, std::size_t d>
QuadratureBoundary<T, d>::QuadratureBoundary(
    const EmbeddedBoundary<T, d>& boundary, const GaussLegendre<T, 1>& rule)
{
    using Face = typename Boundary<T, d>::Face;
    using Piece = typename EmbeddedBoundary<T, d>::Piece;

    // Faces in the parameter space of the grid, which the pieces refer to,
    // or in physical space on the map of a disk, whose inverse pulls the
    // points back
    const Boundary<T, d>& faces = boundary.boundary();
    const std::optional<MappingDisk<T>>& disk = boundary.disk();

    // Elements holding a piece, in increasing order
    std::vector<int> held;

    for (int element = 0; element < boundary.num_elements(); ++element)
        if (!boundary.pieces_on_element(element).empty())
            held.push_back(element);

    // Every piece carries the whole rule
    const int count = rule.num_points();
    const int num_total = boundary.num_pieces() * count;

    elements_ = Eigen::Map<const Eigen::VectorXi>(
        held.data(), static_cast<Eigen::Index>(held.size()));
    offsets_.resize(num_elements() + 1);
    points_.resize(num_total, d);
    weights_.resize(num_total);
    normals_.resize(num_total, d);
    faces_.resize(num_total);
    parameters_.resize(num_total);

    // Buffers reused over the pieces
    Eigen::MatrixX<T> parameters;
    Eigen::VectorX<T> weights;
    Eigen::MatrixX<T> values;
    std::array<Eigen::MatrixX<T>, 1> gradients;
    Eigen::VectorXi actives;
    PointMatrix<T, d> positions;
    std::array<PointMatrix<T, d>, 1> tangents;
    Eigen::VectorX<T> measures;
    PointMatrix<T, d> normals;

    // First point of the next piece
    int first = 0;
    offsets_(0) = 0;

    for (int position = 0; position < num_elements(); ++position) {
        for (const Piece& piece :
             boundary.pieces_on_element(elements_(position))) {
            const Face& face = faces.face(piece.face);
            const std::array<int, 1> first_active{
                face.basis().bspline().axis(0).first_active(
                    piece.face_element)};

            // The rule placed on the interval of the face parameter
            parameters = rule.points();
            weights = rule.weights();
            BoxRule<T, 1>::map_to_parameter_space({piece.start}, {piece.end},
                                                  parameters, weights);

            face.basis().grad_on_element(first_active, parameters, values,
                                         gradients);
            face.basis().active_on_element(piece.face_element, actives);

            // The face carries the points into the parameter space of the
            // grid, its length element |c'(s)| scaling their weights
            face.position_on_element(actives, values, positions);
            face.tangent_on_element(actives, gradients, tangents);

            // On the map of a disk, the points are pulled back one by one,
            // and the normals turn the tangents pulled back with them
            if (disk) {
                pull_back(*disk, positions, tangents[0]);

                normals.resize(count, d);
                normals.col(0) = tangents[0].col(1);
                normals.col(1) = -tangents[0].col(0);
                normals.rowwise().normalize();
                normals *= static_cast<T>(faces.sign(piece.face));
            }
            else {
                faces.normal_on_element(piece.face, actives, gradients,
                                        normals);
            }

            Face::measure_on_element(tangents, measures);

            points_.middleRows(first, count) = positions;
            weights_.segment(first, count) = weights.cwiseProduct(measures);
            normals_.middleRows(first, count) = normals;
            faces_.segment(first, count).setConstant(piece.face);
            parameters_.segment(first, count) = parameters.col(0);
            first += count;
        }

        offsets_(position + 1) = first;
    }
}

template<std::floating_point T, std::size_t d>
QuadratureBoundary<T, d>::QuadratureBoundary(
    const SurrogateBoundary<T, d>& boundary, const GaussLegendre<T, 1>& rule)
{
    using Face = typename SurrogateBoundary<T, d>::Face;

    // Elements holding a face, in increasing order
    std::vector<int> held;

    for (int element = 0; element < boundary.num_elements(); ++element)
        if (!boundary.faces_on_element(element).empty())
            held.push_back(element);

    // Every face carries the whole rule
    const int count = rule.num_points();
    const int num_total = boundary.num_faces() * count;

    elements_ = Eigen::Map<const Eigen::VectorXi>(
        held.data(), static_cast<Eigen::Index>(held.size()));
    offsets_.resize(num_elements() + 1);
    points_.resize(num_total, d);
    weights_.resize(num_total);
    normals_.setZero(num_total, d);
    faces_.resize(num_total);
    parameters_.resize(num_total);

    // Buffers reused over the faces
    Eigen::MatrixX<T> parameters;
    Eigen::VectorX<T> weights;

    // First point of the next face, and its index in the boundary
    int first = 0;
    int index = 0;
    offsets_(0) = 0;

    for (int position = 0; position < num_elements(); ++position) {
        const int element = elements_(position);

        for (const Face& face : boundary.faces_on_element(element)) {
            // A segment, d being two, runs across its direction
            const std::size_t direction =
                static_cast<std::size_t>(face.direction);
            const std::size_t across = 1 - direction;

            // The rule placed on the interval the face spans
            parameters = rule.points();
            weights = rule.weights();
            BoxRule<T, 1>::map_to_parameter_space({face.start[across]},
                                                  {face.end[across]},
                                                  parameters, weights);

            points_.block(first, across, count, 1) = parameters;
            points_.block(first, direction, count, 1)
                .setConstant(face.start[direction]);
            weights_.segment(first, count) = weights;
            normals_.block(first, direction, count, 1)
                .setConstant(static_cast<T>(face.side));
            faces_.segment(first, count).setConstant(index);
            parameters_.segment(first, count) = parameters.col(0);

            first += count;
            ++index;
        }

        offsets_(position + 1) = first;
    }
}

template class QuadratureBoundary<double, 2>;

} // namespace iguana
