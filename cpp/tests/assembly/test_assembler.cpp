/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguana/iguana.hpp>
#include <iguana/utils/multi_index.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <Eigen/SparseLU>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <petscmat.h>

namespace
{

using Catch::Matchers::WithinRel;
using iguana::CellType;
using iguana::CellClassification;
using iguana::KnotVector;
using iguana::TensorGrid;
using Basis = iguana::TensorBSpline<double, 2>;

/// @brief Throws when a PETSc call fails, which fails the test
void check(PetscErrorCode code)
{
    if (code != PETSC_SUCCESS)
        throw std::runtime_error("a PETSc call failed");
}

/// @brief Entries of a PETSc matrix, the explicit zeros of its pattern
///        included
Eigen::SparseMatrix<double, Eigen::RowMajor> to_eigen(Mat matrix)
{
    PetscInt rows = 0;
    PetscInt cols = 0;
    check(MatGetSize(matrix, &rows, &cols));

    std::vector<Eigen::Triplet<double>> entries;

    for (PetscInt row = 0; row < rows; ++row) {
        PetscInt count = 0;
        const PetscInt* columns = nullptr;
        const PetscScalar* values = nullptr;
        check(MatGetRow(matrix, row, &count, &columns, &values));

        for (PetscInt entry = 0; entry < count; ++entry)
            entries.emplace_back(row, columns[entry], values[entry]);

        check(MatRestoreRow(matrix, row, &count, &columns, &values));
    }

    Eigen::SparseMatrix<double, Eigen::RowMajor> result(rows, cols);
    result.setFromTriplets(entries.begin(), entries.end());

    return result;
}

/// @brief Entries of a PETSc vector
Eigen::VectorXd to_eigen(Vec vector)
{
    PetscInt size = 0;
    check(VecGetSize(vector, &size));

    const PetscScalar* values = nullptr;
    check(VecGetArrayRead(vector, &values));
    const Eigen::VectorXd result = Eigen::Map<const Eigen::VectorXd>(values,
                                                                     size);
    check(VecRestoreArrayRead(vector, &values));

    return result;
}

/// @brief PETSc vector of coefficients, destroyed with its scope
class Coefficients
{
public:
    explicit Coefficients(const Eigen::VectorXd& values)
    {
        const PetscInt size = static_cast<PetscInt>(values.size());
        check(VecCreateSeq(PETSC_COMM_SELF, size, &vector_));

        PetscScalar* entries = nullptr;
        check(VecGetArray(vector_, &entries));
        Eigen::Map<Eigen::VectorXd>(entries, size) = values;
        check(VecRestoreArray(vector_, &entries));
    }

    ~Coefficients()
    { static_cast<void>(VecDestroy(&vector_)); }

    Coefficients(const Coefficients&) = delete;
    Coefficients& operator=(const Coefficients&) = delete;

    operator Vec() const
    { return vector_; }

private:
    Vec vector_ = nullptr;
};

/// @brief Stiffness of an assembler, its tangent at zero coefficients when
///        its terms are linear, read back from PETSc
template<typename A>
Eigen::SparseMatrix<double, Eigen::RowMajor> stiffness_of(const A& assembler)
{
    return to_eigen(assembler.tangent());
}

/// @brief Mass of an assembler, read back from PETSc
template<typename A>
Eigen::SparseMatrix<double, Eigen::RowMajor> mass_of(const A& assembler)
{
    return to_eigen(assembler.mass());
}

/// @brief Residual of an assembler, read back from PETSc
template<typename A>
Eigen::VectorXd residual_of(const A& assembler)
{
    return to_eigen(assembler.residual());
}

/// @brief Load of an assembler, the negative of its residual at zero
///        coefficients when its terms are linear, read back from PETSc
template<typename A>
Eigen::VectorXd load_of(const A& assembler)
{
    return -to_eigen(assembler.residual());
}

/// @brief Sides of the rectangle, so that the measure of the map is not one
constexpr double width = 2.;
constexpr double height = 3.;

/// @brief Quadratic basis over uneven knot spans of the unit square, with
///        three elements along the first direction and two along the second
Basis uneven()
{
    return Basis(TensorGrid<double, 2>(
        {KnotVector<double>(2, {0., 0., 0., .2, .6, 1., 1., 1.}),
         KnotVector<double>(2, {0., 0., 0., .7, 1., 1., 1.})}));
}

/// @brief Basis cubic along the first direction and quadratic along the
///        second, over the knot spans of uneven()
Basis cubic_by_quadratic()
{
    return Basis(TensorGrid<double, 2>(
        {KnotVector<double>(3, {0., 0., 0., 0., .2, .6, 1., 1., 1., 1.}),
         KnotVector<double>(2, {0., 0., 0., .7, 1., 1., 1.})}));
}

/// @brief Basis quadratic along the first direction and cubic along the
///        second, over the knot spans of uneven()
Basis quadratic_by_cubic()
{
    return Basis(TensorGrid<double, 2>(
        {KnotVector<double>(2, {0., 0., 0., .2, .6, 1., 1., 1.}),
         KnotVector<double>(3, {0., 0., 0., 0., .7, 1., 1., 1., 1.})}));
}

/// @brief Greville abscissa of a B-spline of degree p, the mean of the p
///        knots t_{i+1}, ..., t_{i+p}
double greville(const KnotVector<double>& knot_vector, int function)
{
    const std::vector<double>& t = knot_vector.values();
    const int degree = knot_vector.degree();
    double sum = 0.;

    for (int k = 1; k <= degree; ++k)
        sum += t[function + k];

    return sum / degree;
}

/// @brief Coefficients of (xi - s)_+^p in a univariate basis of degree p,
///        the products of (t_{i+k} - s)_+ over k = 1, ..., p by Marsden's
///        identity, for s a simple knot or the start of the knot vector,
///        where it gives those of (xi - s)^p
Eigen::VectorXd truncated_power(const KnotVector<double>& knot_vector,
                                double s)
{
    const std::vector<double>& t = knot_vector.values();
    const int degree = knot_vector.degree();
    const int count = static_cast<int>(t.size()) - degree - 1;
    Eigen::VectorXd coefficients = Eigen::VectorXd::Ones(count);

    for (int function = 0; function < count; ++function)
        for (int k = 1; k <= degree; ++k)
            coefficients(function) *= std::max(t[function + k] - s, 0.);

    return coefficients;
}

/// @brief Rectangle [0, width] x [0, height] over a basis, whose control
///        points are the scaled Greville points, so that the map scales
///        each axis by its side
iguana::Patch<Basis, 2> rectangle(const Basis& basis)
{
    iguana::PointMatrix<double, 2> points(basis.num_functions(), 2);
    const int count = basis.axis(0).num_functions();

    for (int function = 0; function < basis.num_functions(); ++function) {
        const int along_x = function % count;
        const int along_y = function / count;

        points(function, 0) = width * greville(basis.axis(0).knots(), along_x);
        points(function, 1) = height * greville(basis.axis(1).knots(), along_y);
    }

    return {basis, points};
}

/// @brief Classification of the six cells of uneven() as one type
CellClassification<double, 2> all_cells(CellType type)
{
    return CellClassification<double, 2>(std::vector<CellType>(6, type));
}

/// @brief Inside cells, except those of the last column along the first
///        direction, which take the given type
CellClassification<double, 2> with_last_column(CellType type)
{
    return CellClassification<double, 2>(
        {CellType::inside, CellType::inside, type,
         CellType::inside, CellType::inside, type});
}

/// @brief Gauss quadrature of the inside cells, exact for the products of
///        quadratic functions through an affine map
iguana::QuadratureDomain<double, 2> inside_quadrature(
    const Basis& basis, const CellClassification<double, 2>& classification)
{
    iguana::QuadratureDomain<double, 2> quadrature;
    quadrature.fill(basis.grid(), classification, CellType::inside,
                    iguana::GaussLegendre<double, 2>(3));

    return quadrature;
}

/// @brief Straight face of a boundary from one point to another
iguana::Boundary<double, 2>::Face segment(const Eigen::RowVector2d& from,
                                          const Eigen::RowVector2d& to)
{
    iguana::PointMatrix<double, 2> points(2, 2);
    points << from, to;

    const iguana::TensorBSpline<double, 1> line(
        {iguana::BSpline<double>(1, {0., 0., 1., 1.})});

    return {iguana::TensorNURBS<double, 1>(line, Eigen::Vector2d::Ones()),
            points};
}

/// @brief Corners of a tilted quadrilateral inside the rectangle,
///        counterclockwise, whose sides cross the knot lines
std::array<Eigen::RowVector2d, 4> quadrilateral()
{
    return {Eigen::RowVector2d(.3, .4), Eigen::RowVector2d(1.7, .6),
            Eigen::RowVector2d(1.5, 2.6), Eigen::RowVector2d(.4, 2.2)};
}

/// @brief Quadratic basis of five by five elements of the unit square
Basis five_by_five()
{
    const KnotVector<double> fifths(
        2, {0., 0., 0., .2, .4, .6, .8, 1., 1., 1.});

    return Basis(TensorGrid<double, 2>({fifths, fifths}));
}

/// @brief Corners of a tilted quadrilateral inside the rectangle,
///        counterclockwise, whose sides cross the knot lines of
///        five_by_five() and stay a cell away from the edge of its grid, as
///        the faces of the generalized shifted boundary method need
std::array<Eigen::RowVector2d, 4> inner_corners()
{
    return {Eigen::RowVector2d(.5, .7), Eigen::RowVector2d(1.5, .8),
            Eigen::RowVector2d(1.4, 2.3), Eigen::RowVector2d(.6, 2.2)};
}

/// @brief The quadrilateral of inner_corners(), one face per side
iguana::Boundary<double, 2> inner_quadrilateral()
{
    const std::array<Eigen::RowVector2d, 4> corners = inner_corners();
    std::vector<iguana::Boundary<double, 2>::Face> faces;

    for (std::size_t side = 0; side < 4; ++side)
        faces.push_back(segment(corners[side], corners[(side + 1) % 4]));

    return {faces, {1, 1, 1, 1}};
}

/// @brief Data of b . x at the closest points of some points, which a
///        projection gives in parameter space, where the map scales each axis
///        by its side
Eigen::VectorXd linear_data(
    const Eigen::MatrixXd& points,
    const iguana::BoundaryProjection<double>& projection,
    const Eigen::Vector2d& b)
{
    const Eigen::MatrixXd closest = points + projection.distances;

    return width * b(0) * closest.col(0) + height * b(1) * closest.col(1);
}

/// @brief Quadrature of the boundary of a quadrilateral in a patch, with
///        five points per piece, as biquadratic functions are of degree four
///        along a line and their products integrate exactly
iguana::QuadratureBoundary<double, 2> boundary_quadrature(
    const iguana::Patch<Basis, 2>& patch,
    const std::array<Eigen::RowVector2d, 4>& corners)
{
    std::vector<iguana::Boundary<double, 2>::Face> faces;

    for (std::size_t side = 0; side < 4; ++side)
        faces.push_back(segment(corners[side], corners[(side + 1) % 4]));

    const iguana::EmbeddedBoundary<double, 2> embedded(
        patch, iguana::Boundary<double, 2>(faces, {1, 1, 1, 1}));

    return {embedded, iguana::GaussLegendre<double, 1>(5)};
}

/// @brief Corners of the rectangle, counterclockwise
std::array<Eigen::RowVector2d, 4> rectangle_corners()
{
    return {Eigen::RowVector2d(0., 0.), Eigen::RowVector2d(width, 0.),
            Eigen::RowVector2d(width, height),
            Eigen::RowVector2d(0., height)};
}

/// @brief Linear multipliers of two elements on each side of a
///        quadrilateral, in the parameter of its faces from zero to one
std::vector<iguana::BSpline<double>> side_bases()
{
    return std::vector<iguana::BSpline<double>>(
        4, iguana::BSpline<double>(1, {0., 0., .5, 1., 1.}));
}

/**
 * @brief Coefficients of the multipliers of side_bases() along the sides of
 *        a quadrilateral that give a function linear along each side: its
 *        values at the start, middle and end of each
 *
 * @param corners Corners of the quadrilateral, counterclockwise
 * @param function Value at a point of a side, given with the outward
 *        normal of the side
 */
template<typename Function>
Eigen::VectorXd side_coefficients(
    const std::array<Eigen::RowVector2d, 4>& corners,
    const Function& function)
{
    Eigen::VectorXd coefficients(12);

    for (std::size_t side = 0; side < 4; ++side) {
        const Eigen::RowVector2d& from = corners[side];
        const Eigen::RowVector2d along = corners[(side + 1) % 4] - from;
        const Eigen::RowVector2d normal =
            Eigen::RowVector2d(along(1), -along(0)).normalized();

        for (std::size_t node = 0; node < 3; ++node)
            coefficients(static_cast<Eigen::Index>(3 * side + node)) =
                function(from + static_cast<double>(node) / 2. * along,
                         normal);
    }

    return coefficients;
}

/// @brief Greville abscissae of every function of a univariate basis
Eigen::VectorXd grevilles(const KnotVector<double>& knot_vector)
{
    const int count = static_cast<int>(knot_vector.values().size())
                      - knot_vector.degree() - 1;
    Eigen::VectorXd result(count);

    for (int function = 0; function < count; ++function)
        result(function) = greville(knot_vector, function);

    return result;
}

/// @brief Coefficients of xi^2 in a univariate basis of degree p, at least
///        two, its blossom at the knots t_{i+1}, ..., t_{i+p}: the mean of
///        the products of their pairs
Eigen::VectorXd squares(const KnotVector<double>& knot_vector)
{
    const std::vector<double>& t = knot_vector.values();
    const int degree = knot_vector.degree();
    const int count = static_cast<int>(t.size()) - degree - 1;
    const double pairs = degree * (degree - 1) / 2.;
    Eigen::VectorXd result = Eigen::VectorXd::Zero(count);

    for (int function = 0; function < count; ++function) {
        for (int k = 1; k <= degree; ++k) {
            for (int l = k + 1; l <= degree; ++l)
                result(function) += t[function + k] * t[function + l];
        }

        result(function) /= pairs;
    }

    return result;
}

/// @brief Coefficients of a product of a polynomial along x and one along
///        y in a basis on the elements of rectangle(), given by their
///        coefficients along each direction, the first running fastest
Eigen::VectorXd product(const Eigen::VectorXd& along_x,
                        const Eigen::VectorXd& along_y)
{
    return (along_x * along_y.transpose()).reshaped();
}

/// @brief Coefficients of the flow u = (x^2, −2 x y), which has no
///        divergence, with the pressure p = x + y, in a space of block size
///        three on a rectangle() with every cell inside: those of x^2 and
///        x y from the blossoms of each direction, those of x + y at the
///        control points, component c of function k at 3 k + c
Eigen::VectorXd quadratic_flow(const iguana::Patch<Basis, 2>& patch)
{
    const Basis& basis = patch.basis();
    const KnotVector<double>& along_x = basis.grid().knots(0);
    const KnotVector<double>& along_y = basis.grid().knots(1);
    const Eigen::VectorXd ones_y =
        Eigen::VectorXd::Ones(basis.axis(1).num_functions());

    Eigen::MatrixXd components(3, basis.num_functions());
    components.row(0) =
        product(width * width * truncated_power(along_x, 0.), ones_y)
            .transpose();
    components.row(1) = product(-2. * width * grevilles(along_x),
                                height * grevilles(along_y))
                            .transpose();
    components.row(2) =
        (patch.coefficients() * Eigen::Vector2d(1., 1.)).transpose();

    return components.reshaped();
}

/// @brief Trace of one component of a field of two, the values of the
///        functions in the rows of that component and zeros in the others
class Component final : public iguana::Trace<Basis, 2>
{
public:
    explicit Component(Eigen::Index component) : component_(component)
    {
    }

    iguana::ValueFlags flags() const noexcept override
    { return {}; }

    std::size_t field(std::size_t) const noexcept override
    { return 0; }

    void local_trace(const iguana::ElementValues<Basis, 2>& values,
                     Eigen::MatrixXd& trace) const override
    {
        const Eigen::Index rows = values.values().rows();
        trace.setZero(2 * rows, values.values().cols());
        trace.middleRows(component_ * rows, rows) = values.values();
    }

private:
    Eigen::Index component_;
};

/// @brief Coefficients of the field A x in a space of block size two on a
///        rectangle with every cell inside, its values at the control points
///        through the affine map, component c of function k at 2 k + c, the
///        column-major order of a matrix of a column per function
Eigen::VectorXd linear_vector_field(const iguana::Patch<Basis, 2>& patch,
                                    const Eigen::Matrix2d& a)
{
    const Eigen::MatrixXd components =
        (patch.coefficients() * a.transpose()).transpose();

    return components.reshaped();
}

/// @brief Trace of one field of a mixed space whose fields have one
///        component each, the values of its functions in its rows, after
///        those of the fields before it, and zeros in the others
class FieldTrace final : public iguana::Trace<Basis, 2>
{
public:
    explicit FieldTrace(std::size_t field) : field_(field)
    {
    }

    iguana::ValueFlags flags() const noexcept override
    { return {}; }

    std::size_t field(std::size_t) const noexcept override
    { return field_; }

    void local_trace(const iguana::ElementValues<Basis, 2>& values,
                     Eigen::MatrixXd& trace) const override
    {
        Eigen::Index offset = 0;
        Eigen::Index rows = 0;

        for (std::size_t other = 0; other < values.num_fields(); ++other) {
            if (other < field_)
                offset += values.values(other).rows();

            rows += values.values(other).rows();
        }

        const Eigen::MatrixXd& own = values.values(field_);
        trace.setZero(rows, own.cols());
        trace.middleRows(offset, own.rows()) = own;
    }

private:
    std::size_t field_;
};

/// @brief Matrix that places the degrees of freedom of a field at its range
///        of a mixed space, with a one at (offset + i, i)
Eigen::MatrixXd placement(int num_dofs, int offset, int count)
{
    Eigen::MatrixXd place = Eigen::MatrixXd::Zero(num_dofs, count);
    place.middleRows(offset, count).setIdentity();

    return place;
}

/// @brief Whether a matrix has the entries of another, up to rounding
///        relative to the largest
bool near(const Eigen::MatrixXd& computed, const Eigen::MatrixXd& expected)
{
    return (computed - expected).cwiseAbs().maxCoeff()
           <= 1e-12 * expected.cwiseAbs().maxCoeff();
}

/**
 * @brief Part of the change of the residual of a linear system, from zero
 *        to random coefficients c, that its tangent leaves out, relative to
 *        the change
 *
 *     |R(c) - R(0) - J c| / |R(c) - R(0)|
 *
 * @details The residual of a linear system changes by its tangent times
 *          the coefficients, so the part is zero up to round-off when each
 *          term gathers its coefficients where its local residual and
 *          tangent place their rows
 *
 * @param assembler Assembler of the system, cleared before each assembly
 * @param num_dofs Number of degrees of freedom of its space
 * @param assemble Adds every term of the system at given coefficients
 */
template<typename A, typename Assemble>
double tangent_defect(A& assembler, int num_dofs, const Assemble& assemble)
{
    const Eigen::VectorXd coefficients = Eigen::VectorXd::Random(num_dofs);

    assembler.clear();
    assemble(Coefficients(Eigen::VectorXd::Zero(num_dofs)));
    const Eigen::VectorXd at_zero = residual_of(assembler);

    assembler.clear();
    assemble(Coefficients(coefficients));
    const Eigen::VectorXd change = residual_of(assembler) - at_zero;

    return (change - stiffness_of(assembler) * coefficients).cwiseAbs()
               .maxCoeff()
           / change.cwiseAbs().maxCoeff();
}

/**
 * @brief Checks an assembled elasticity system on a box of several elements,
 *        whose control points are the scaled Greville points. At rest: the
 *        energy of linear fields, rigid motions in its kernel, the load of a
 *        constant force and the mass of constant fields. Away from rest: no
 *        residual at a large rotation, at coefficients that are not zero
 */
template<std::size_t n>
void check_elastic_system()
{
    using Spline = iguana::TensorBSpline<double, n>;

    constexpr double lame = 1.2;
    constexpr double shear_modulus = .7;
    const std::array<double, 3> sides{2., 3., .5};
    const std::array<KnotVector<double>, 3> along{
        KnotVector<double>(2, {0., 0., 0., .4, 1., 1., 1.}),
        KnotVector<double>(2, {0., 0., 0., .3, .7, 1., 1., 1.}),
        KnotVector<double>(2, {0., 0., 0., .6, 1., 1., 1.})};

    const auto first_knots = [&along]() -> std::array<KnotVector<double>, n> {
        if constexpr (n == 2)
            return {along[0], along[1]};
        else if constexpr (n == 3)
            return along;
    };

    const Spline basis{TensorGrid<double, n>(first_knots())};
    std::array<int, n> counts{};

    for (std::size_t direction = 0; direction < n; ++direction)
        counts[direction] = basis.axis(direction).num_functions();

    iguana::PointMatrix<double, n> points(basis.num_functions(), n);
    double volume = 1.;

    for (std::size_t direction = 0; direction < n; ++direction)
        volume *= sides[direction];

    for (int function = 0; function < basis.num_functions(); ++function) {
        const std::array<int, n> index = iguana::unflatten(function, counts);

        for (std::size_t direction = 0; direction < n; ++direction)
            points(function, direction) =
                sides[direction]
                * greville(along[direction], index[direction]);
    }

    const iguana::Patch<Spline, n> patch(basis, points);
    const std::vector<CellType> inside(
        static_cast<std::size_t>(basis.grid().num_elements()),
        CellType::inside);
    const CellClassification<double, n> classification(inside);
    const iguana::FunctionSpace<Spline> space(basis, classification,
                                              static_cast<int>(n));

    // Three points integrate the products of quadratic functions exactly
    iguana::QuadratureDomain<double, n> cells;
    cells.fill(basis.grid(), classification, CellType::inside,
               iguana::GaussLegendre<double, n>(3));

    const iguana::ElasticityElement<Spline, n> element(lame, shear_modulus);
    const Eigen::VectorXd force = Eigen::VectorXd::LinSpaced(n, 1., 2.);
    const Eigen::MatrixXd source =
        force.transpose().replicate(cells.num_points(), 1);

    iguana::Assembler<Spline, n> assembler(space, patch);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));
    assembler.assemble_tangent(element, cells, source, zero);
    assembler.assemble_residual(element, cells, source, zero);
    assembler.assemble_mass(element, cells);

    // The coefficients of A x + t, the components of each function together
    const auto field = [&points](const Eigen::MatrixXd& a,
                                 const Eigen::VectorXd& t) {
        Eigen::MatrixXd values =
            (points * a.transpose()).rowwise() + t.transpose();
        values.transposeInPlace();

        return Eigen::VectorXd(
            Eigen::Map<const Eigen::VectorXd>(values.data(), values.size()));
    };

    const Eigen::Matrix3d full_a{{1., -2., .3}, {3., .5, -1.}, {.2, 1.5, -.7}};
    const Eigen::Matrix3d full_b{{-1., 2., .4}, {.5, 4., -.2}, {1.1, -.3, .9}};
    const Eigen::MatrixXd a = full_a.topLeftCorner(n, n);
    const Eigen::MatrixXd b = full_b.topLeftCorner(n, n);
    const Eigen::VectorXd none = Eigen::VectorXd::Zero(n);
    const Eigen::MatrixXd flat = Eigen::MatrixXd::Zero(n, n);

    const Eigen::SparseMatrix<double, Eigen::RowMajor> stiffness =
        stiffness_of(assembler);

    // ( 2μ ε(u), ε(v) )_Ω + ( λ div u, div v )_Ω of the linear fields
    const Eigen::MatrixXd strain_a = (a + a.transpose()) / 2.;
    const Eigen::MatrixXd strain_b = (b + b.transpose()) / 2.;
    const double energy =
        volume * (2. * shear_modulus * strain_a.cwiseProduct(strain_b).sum()
                  + lame * a.trace() * b.trace());

    REQUIRE_THAT(field(b, none).dot(stiffness * field(a, none)),
                 WithinRel(energy, 1e-12));

    // Rigid motions store no energy
    const Eigen::VectorXd rigid = field(a - a.transpose(), force);

    REQUIRE((stiffness * rigid).cwiseAbs().maxCoeff()
            < 1e-12 * stiffness.coeffs().cwiseAbs().maxCoeff());

    // The load and mass of constant fields, whose functions sum to one
    const Eigen::VectorXd one = Eigen::VectorXd::LinSpaced(n, 3., -1.);
    const Eigen::VectorXd constant = field(flat, one);

    REQUIRE_THAT(constant.dot(load_of(assembler)),
                 WithinRel(volume * force.dot(one), 1e-12));
    REQUIRE_THAT(constant.dot(mass_of(assembler) * field(flat, force)),
                 WithinRel(volume * force.dot(one), 1e-12));

    // A large rotation stores no energy either
    const double angle = 1.2;
    Eigen::MatrixXd turn = Eigen::MatrixXd::Zero(n, n);
    turn(0, 0) = turn(1, 1) = std::cos(angle) - 1.;
    turn(1, 0) = std::sin(angle);
    turn(0, 1) = -turn(1, 0);

    assembler.clear();
    assembler.assemble_residual(element, cells,
                                Eigen::MatrixXd::Zero(cells.num_points(), n),
                                Coefficients(field(turn, one)));

    REQUIRE(residual_of(assembler).cwiseAbs().maxCoeff() < 1e-12);
}

/**
 * @brief Rectangle of six by four quadratic elements on THB splines,
 *        refined by the box of its first element and then by that of the
 *        first fine one, three levels graded
 */
iguana::Patch<iguana::THBSpline<double, 2>, 2> refined_rectangle()
{
    const Basis coarse(TensorGrid<double, 2>(
        {KnotVector<double>(2, {0., 0., 0., 1. / 6., 1. / 3., .5, 2. / 3.,
                                5. / 6., 1., 1., 1.}),
         KnotVector<double>(2, {0., 0., 0., .25, .5, .75, 1., 1., 1.})}));
    const iguana::HierarchicalGrid<double, 2> once = refine_admissible(
        iguana::HierarchicalGrid<double, 2>(coarse.grid()),
        std::vector<int>{0}, true);
    const iguana::HierarchicalGrid<double, 2> grid =
        refine_admissible(once, std::vector<int>{once.offset(1)}, true);

    return refine(rectangle(coarse), grid);
}

/**
 * @brief Solution of the linear system of an assembler with the held
 *        degrees of freedom at their values and the others solved for
 */
template<typename A>
Eigen::VectorXd solve_holding(const A& assembler, const Eigen::VectorXd& values,
                              const std::vector<bool>& held)
{
    const Eigen::SparseMatrix<double, Eigen::RowMajor> stiffness =
        stiffness_of(assembler);
    std::vector<int> free;
    std::vector<int> position(held.size(), -1);

    for (std::size_t dof = 0; dof < held.size(); ++dof) {
        if (!held[dof]) {
            position[dof] = static_cast<int>(free.size());
            free.push_back(static_cast<int>(dof));
        }
    }

    // The rows and columns of the free degrees of freedom
    std::vector<Eigen::Triplet<double>> entries;

    for (int row = 0; row < stiffness.outerSize(); ++row) {
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(
                 stiffness, row);
             it; ++it) {
            const int i = position[static_cast<std::size_t>(it.row())];
            const int j = position[static_cast<std::size_t>(it.col())];

            if (i >= 0 && j >= 0)
                entries.emplace_back(i, j, it.value());
        }
    }

    const Eigen::Index num_free = std::ssize(free);
    Eigen::SparseMatrix<double> reduced(num_free, num_free);
    reduced.setFromTriplets(entries.begin(), entries.end());

    // The held values move to the right-hand side
    Eigen::VectorXd known = values;
    known(free).setZero();
    const Eigen::VectorXd right =
        (load_of(assembler) - stiffness * known)(free);

    Eigen::SparseLU<Eigen::SparseMatrix<double>> solver(reduced);
    REQUIRE(solver.info() == Eigen::Success);

    const Eigen::VectorXd solved = solver.solve(right);
    Eigen::VectorXd solution = values;
    solution(free) = solved;

    return solution;
}

} // namespace

TEST_CASE("The Poisson system of a rectangle integrates exactly",
          "[assembler]")
{
    const Basis basis = uneven();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const CellClassification<double, 2> classification =
        with_last_column(CellType::inside);
    const iguana::FunctionSpace<Basis> space(basis, classification);
    const iguana::QuadratureDomain<double, 2> quadrature =
        inside_quadrature(basis, classification);
    const iguana::PoissonElement<Basis, 2> element;

    iguana::Assembler<Basis, 2> assembler(space, patch);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));

    // The source f = y, with y = height times the second parameter
    const Eigen::VectorXd source = height * quadrature.points().col(1);

    assembler.assemble_tangent(element, quadrature, source, zero);
    assembler.assemble_residual(element, quadrature, source, zero);

    const Eigen::SparseMatrix<double, Eigen::RowMajor> stiffness =
        stiffness_of(assembler);

    // With every cell inside, each function keeps its own index, and the
    // coefficients of b . x are b . x_i at the control points
    const Eigen::Vector2d b(1., -2.);
    const Eigen::VectorXd u = patch.coefficients() * b;
    const double area = width * height;

    REQUIRE_THAT(u.dot(stiffness * u),
                 WithinRel(b.squaredNorm() * area, 1e-12));

    // The functions sum to one, so constants have no energy and the load
    // sums to the integral of y
    const Eigen::VectorXd constant =
        Eigen::VectorXd::Ones(space.dof_map().num_dofs());

    REQUIRE((stiffness * constant).cwiseAbs().maxCoeff() < 1e-12);
    REQUIRE_THAT(load_of(assembler).sum(),
                 WithinRel(width * height * height / 2., 1e-12));
}

TEST_CASE("A space of another basis on the elements of the patch assembles "
          "the Poisson system", "[assembler]")
{
    // A space cubic along the first direction on the quadratic rectangle,
    // whose elements it shares
    const iguana::Patch<Basis, 2> patch = rectangle(uneven());
    const Basis basis = cubic_by_quadratic();
    const CellClassification<double, 2> classification =
        all_cells(CellType::inside);
    const iguana::FunctionSpace<Basis> space(basis, classification);
    const iguana::QuadratureDomain<double, 2> quadrature =
        inside_quadrature(basis, classification);
    const iguana::PoissonElement<Basis, 2> element;

    iguana::Assembler<Basis, 2> assembler(space, patch);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));

    // The source f = y, with y = height times the second parameter
    const Eigen::VectorXd source = height * quadrature.points().col(1);

    assembler.assemble_tangent(element, quadrature, source, zero);
    assembler.assemble_residual(element, quadrature, source, zero);

    const Eigen::SparseMatrix<double, Eigen::RowMajor> stiffness =
        stiffness_of(assembler);

    // Every spline space holds the linear fields, whose coefficients are
    // b . x at the Greville points of its own basis
    const Eigen::Vector2d b(1., -2.);
    const int count = basis.axis(0).num_functions();
    Eigen::VectorXd u(basis.num_functions());

    for (int function = 0; function < basis.num_functions(); ++function)
        u(function) =
            b(0) * width * greville(basis.grid().knots(0), function % count)
            + b(1) * height
                  * greville(basis.grid().knots(1), function / count);

    REQUIRE_THAT(u.dot(stiffness * u),
                 WithinRel(b.squaredNorm() * width * height, 1e-12));

    const Eigen::VectorXd constant =
        Eigen::VectorXd::Ones(space.dof_map().num_dofs());

    REQUIRE((stiffness * constant).cwiseAbs().maxCoeff() < 1e-12);
    REQUIRE_THAT(load_of(assembler).sum(),
                 WithinRel(width * height * height / 2., 1e-12));
}

TEST_CASE("An assembler needs a space on the elements of the patch",
          "[assembler]")
{
    const iguana::Patch<Basis, 2> patch = rectangle(uneven());
    const iguana::FunctionSpace<Basis> space(
        five_by_five(),
        CellClassification<double, 2>(
            std::vector<CellType>(25, CellType::inside)));

    REQUIRE_THROWS_AS((iguana::Assembler<Basis, 2>(space, patch)),
                      std::invalid_argument);
}

TEST_CASE("The Poisson system leaves out the functions of outside cells",
          "[assembler]")
{
    const Basis basis = uneven();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const CellClassification<double, 2> classification =
        with_last_column(CellType::outside);
    const iguana::FunctionSpace<Basis> space(basis, classification);
    const iguana::QuadratureDomain<double, 2> quadrature =
        inside_quadrature(basis, classification);
    const iguana::PoissonElement<Basis, 2> element;

    iguana::Assembler<Basis, 2> assembler(space, patch);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));
    const Eigen::VectorXd ones = Eigen::VectorXd::Ones(quadrature.num_points());

    assembler.assemble_tangent(element, quadrature, ones, zero);
    assembler.assemble_residual(element, quadrature, ones, zero);

    // The degrees of freedom number the functions compactly, and those
    // left sum to one over the inside cells, the parameters [0, .6] x [0, 1]
    const Eigen::VectorXd constant =
        Eigen::VectorXd::Ones(space.dof_map().num_dofs());

    REQUIRE((stiffness_of(assembler) * constant).cwiseAbs().maxCoeff() < 1e-12);
    REQUIRE_THAT(load_of(assembler).sum(),
                 WithinRel(.6 * width * height, 1e-12));
}

TEST_CASE("A cleared assembler assembles the same system again",
          "[assembler]")
{
    const Basis basis = uneven();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const CellClassification<double, 2> classification =
        with_last_column(CellType::inside);
    const iguana::FunctionSpace<Basis> space(basis, classification);
    const iguana::QuadratureDomain<double, 2> quadrature =
        inside_quadrature(basis, classification);
    const iguana::PoissonElement<Basis, 2> element;

    iguana::Assembler<Basis, 2> assembler(space, patch);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));
    const Eigen::VectorXd ones = Eigen::VectorXd::Ones(quadrature.num_points());

    assembler.assemble_tangent(element, quadrature, ones, zero);
    assembler.assemble_residual(element, quadrature, ones, zero);

    const Eigen::MatrixXd stiffness(stiffness_of(assembler));
    const Eigen::VectorXd load = load_of(assembler);

    // Assembling again after clearing gives the same system, not twice it
    assembler.clear();
    assembler.assemble_tangent(element, quadrature, ones, zero);
    assembler.assemble_residual(element, quadrature, ones, zero);

    const Eigen::MatrixXd again(stiffness_of(assembler));

    REQUIRE((again - stiffness).cwiseAbs().maxCoeff() < 1e-12);
    REQUIRE((load_of(assembler) - load).cwiseAbs().maxCoeff() < 1e-12);
}

TEST_CASE("A form adds its integrals in three passes, with its data as it "
          "is then", "[assembler][form]")
{
    const Basis basis = uneven();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const CellClassification<double, 2> classification =
        with_last_column(CellType::inside);
    const iguana::FunctionSpace<Basis> space(basis, classification);
    const iguana::QuadratureDomain<double, 2> quadrature =
        inside_quadrature(basis, classification);
    const iguana::PoissonElement<Basis, 2> element;

    Eigen::VectorXd source = Eigen::VectorXd::Ones(quadrature.num_points());
    const Eigen::VectorXd weights = Eigen::VectorXd::Constant(6, .5);

    iguana::Form<Basis, 2> form;
    form.add_domain_integral(element, quadrature, source, weights);
    form.add_mass_integral(element, quadrature, weights);

    // The form reads the source where it lies, so values set after it was
    // built reach the assembly
    source.setLinSpaced(0., 1.);

    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));
    iguana::Assembler<Basis, 2> by_form(space, patch);
    form.assemble_tangent(by_form, zero);
    form.assemble_residual(by_form, zero);
    form.assemble_mass(by_form);

    iguana::Assembler<Basis, 2> by_terms(space, patch);
    by_terms.assemble_tangent(element, quadrature, source, weights, zero);
    by_terms.assemble_residual(element, quadrature, source, weights, zero);
    by_terms.assemble_mass(element, quadrature, weights);

    REQUIRE((stiffness_of(by_form) - stiffness_of(by_terms)).norm() == 0.);
    REQUIRE((mass_of(by_form) - mass_of(by_terms)).norm() == 0.);
    REQUIRE((load_of(by_form) - load_of(by_terms)).norm() == 0.);
}

TEST_CASE("An assembler needs one source value per point and one "
          "coefficient per degree of freedom", "[assembler]")
{
    const Basis basis = uneven();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const CellClassification<double, 2> classification =
        with_last_column(CellType::inside);
    const iguana::FunctionSpace<Basis> space(basis, classification);
    const iguana::QuadratureDomain<double, 2> quadrature =
        inside_quadrature(basis, classification);
    const iguana::PoissonElement<Basis, 2> element;

    iguana::Assembler<Basis, 2> assembler(space, patch);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));

    // One value short of the points
    const Eigen::VectorXd source =
        Eigen::VectorXd::Ones(quadrature.num_points() - 1);

    REQUIRE_THROWS_AS(assembler.assemble_residual(element, quadrature, source,
                                                  zero),
                      std::invalid_argument);

    // One coefficient short of the degrees of freedom
    const Eigen::VectorXd ones = Eigen::VectorXd::Ones(quadrature.num_points());
    const Coefficients short_coefficients(
        Eigen::VectorXd::Zero(space.num_dofs() - 1));

    REQUIRE_THROWS_AS(assembler.assemble_tangent(element, quadrature, ones,
                                                 short_coefficients),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assembler.assemble_residual(element, quadrature, ones,
                                                  short_coefficients),
                      std::invalid_argument);
}

TEST_CASE("Cell weights weight the test functions of each cell",
          "[assembler]")
{
    const Basis basis = uneven();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);

    // Every cell of the space keeps its functions, and the quadrature holds
    // them type after type, in another order than the grid's
    const std::vector<CellType> cell_types{
        CellType::inside, CellType::cut, CellType::outside,
        CellType::cut, CellType::inside, CellType::outside};
    const CellClassification<double, 2> classification(cell_types);
    const iguana::FunctionSpace<Basis> space(basis,
                                             all_cells(CellType::inside));

    iguana::QuadratureDomain<double, 2> quadrature;

    for (const CellType type :
         {CellType::inside, CellType::cut, CellType::outside})
        quadrature.fill(basis.grid(), classification, type,
                        iguana::GaussLegendre<double, 2>(3));

    // Weights such as volume fractions, zero on the outside cells
    Eigen::VectorXd cell_weights(6);
    cell_weights << 1., .3, 0., .6, 1., 0.;

    const iguana::PoissonElement<Basis, 2> element;
    const Eigen::VectorXd source =
        Eigen::VectorXd::Ones(quadrature.num_points());

    iguana::Assembler<Basis, 2> assembler(space, patch);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));
    assembler.assemble_tangent(element, quadrature, source, cell_weights,
                               zero);
    assembler.assemble_residual(element, quadrature, source, cell_weights,
                                zero);

    // The cells span .2, .4 and .4 along x, scaled by the width, and .7 and
    // .3 along y, scaled by the height
    const std::array<double, 3> widths{.2 * width, .4 * width, .4 * width};
    const std::array<double, 2> heights{.7 * height, .3 * height};
    double weighted_area = 0.;

    for (int cell = 0; cell < 6; ++cell)
        weighted_area += cell_weights(cell) * widths[cell % 3]
                         * heights[cell / 3];

    // The functions sum to one, so the load of a unit source is the weighted
    // area, and so is the energy of x, whose gradient has unit length
    const Eigen::VectorXd x = patch.coefficients().col(0);

    REQUIRE_THAT(load_of(assembler).sum(), WithinRel(weighted_area, 1e-12));
    REQUIRE_THAT(x.dot(stiffness_of(assembler) * x),
                 WithinRel(weighted_area, 1e-12));

    // One weight short of the cells
    const Eigen::VectorXd short_weights = cell_weights.head(5);

    REQUIRE_THROWS_AS(assembler.assemble_tangent(element, quadrature, source,
                                                 short_weights, zero),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assembler.assemble_residual(element, quadrature, source,
                                                  short_weights, zero),
                      std::invalid_argument);
}

TEST_CASE("The pattern pairs the degrees of freedom of each element, and of "
          "the two cells of each face when coupled, and keeps them when an "
          "assembly adds zeros", "[assembler]")
{
    const iguana::Patch<Basis, 2> patch = rectangle(uneven());

    // A field of two components, cubic by quadratic, then a quadratic one,
    // with the last column of cells outside, where they have no degrees of
    // freedom
    const CellClassification<double, 2> classification =
        with_last_column(CellType::outside);
    const iguana::FunctionSpace<Basis> vector(cubic_by_quadratic(),
                                              classification, 2);
    const iguana::FunctionSpace<Basis> scalar(uneven(), classification);
    const iguana::MixedFunctionSpace<Basis> space({vector, scalar});
    const int num_dofs = space.num_dofs();

    // A Stokes element on them, whose pressure block adds zeros
    const iguana::StokesElement<Basis, 2> element(1.);
    const iguana::QuadratureDomain<double, 2> quadrature =
        inside_quadrature(uneven(), classification);
    const Eigen::MatrixXd source =
        Eigen::MatrixXd::Zero(quadrature.num_points(), 2);
    const Coefficients zero(Eigen::VectorXd::Zero(num_dofs));

    // The entries the stiffness stores, its explicit zeros included
    const auto stored = [num_dofs](const auto& assembler) {
        const Eigen::SparseMatrix<double, Eigen::RowMajor> stiffness =
            stiffness_of(assembler);
        Eigen::MatrixX<bool> pattern =
            Eigen::MatrixX<bool>::Constant(num_dofs, num_dofs, false);

        for (int row = 0; row < num_dofs; ++row) {
            for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator
                     entry(stiffness, row);
                 entry; ++entry)
                pattern(entry.row(), entry.col()) = true;
        }

        return pattern;
    };

    for (const bool couple_faces : {false, true}) {
        // Every pair on a cell and, with the faces coupled, on the cell and
        // the next one along each direction, cell = column + 3 row
        Eigen::MatrixX<bool> expected =
            Eigen::MatrixX<bool>::Constant(num_dofs, num_dofs, false);
        std::vector<int> dofs;
        std::vector<int> next;

        for (int cell = 0; cell < 6; ++cell) {
            space.dofs_on_element(cell, dofs);

            for (const int row : dofs) {
                for (const int col : dofs)
                    expected(row, col) = true;
            }

            std::vector<int> neighbours;

            if (couple_faces && cell % 3 < 2)
                neighbours.push_back(cell + 1);

            if (couple_faces && cell < 3)
                neighbours.push_back(cell + 3);

            for (const int neighbour : neighbours) {
                space.dofs_on_element(neighbour, next);

                for (const int row : dofs) {
                    for (const int col : next) {
                        expected(row, col) = true;
                        expected(col, row) = true;
                    }
                }
            }
        }

        // The explicit zeros of the stiffness before any assembly, which
        // the zero entries of an assembly leave in place
        iguana::Assembler<Basis, 2> assembler(space, patch, couple_faces);

        REQUIRE(stored(assembler) == expected);

        assembler.assemble_tangent(element, quadrature, source, zero);

        REQUIRE(stored(assembler) == expected);
    }
}

TEST_CASE("The mass of an element shares the pattern of the stiffness",
          "[assembler]")
{
    const Basis basis = uneven();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const CellClassification<double, 2> classification =
        all_cells(CellType::inside);
    const iguana::FunctionSpace<Basis> space(basis, classification);
    const iguana::QuadratureDomain<double, 2> quadrature =
        inside_quadrature(basis, classification);
    const iguana::PoissonElement<Basis, 2> element;

    // With every cell inside, each function keeps its own index, and the
    // coefficients of x are the first coordinates of the control points
    const Eigen::VectorXd x = patch.coefficients().col(0);

    iguana::Assembler<Basis, 2> assembler(space, patch, true);
    assembler.assemble_mass(element, quadrature);

    // x^T M x is the integral of x^2 over the rectangle, into a matrix with
    // the pattern of the stiffness, faces coupled included
    REQUIRE_THAT(x.dot(mass_of(assembler) * x),
                 WithinRel(height * std::pow(width, 3) / 3., 1e-12));
    REQUIRE(mass_of(assembler).nonZeros()
            == stiffness_of(assembler).nonZeros());

    // Weighted, each cell counts its integral of x^2 by its weight, its
    // columns spanning .2, .4 and .4 along x and its rows .7 and .3 along y
    Eigen::VectorXd cell_weights(6);
    cell_weights << 1., .3, 0., .6, 1., 0.;
    const std::array<double, 4> columns{0., .2 * width, .6 * width, width};
    const std::array<double, 2> heights{.7 * height, .3 * height};
    double expected = 0.;

    for (std::size_t cell = 0; cell < 6; ++cell) {
        const double from = columns[cell % 3];
        const double to = columns[cell % 3 + 1];
        expected += cell_weights(static_cast<Eigen::Index>(cell))
                    * (to * to * to - from * from * from) / 3.
                    * heights[cell / 3];
    }

    assembler.clear();

    REQUIRE(mass_of(assembler).nonZeros()
            == stiffness_of(assembler).nonZeros());
    REQUIRE(mass_of(assembler).norm() == 0.);

    assembler.assemble_mass(element, quadrature, cell_weights);

    REQUIRE_THAT(x.dot(mass_of(assembler) * x), WithinRel(expected, 1e-12));

    // One weight short of the cells
    const Eigen::VectorXd short_weights = cell_weights.head(5);

    REQUIRE_THROWS_AS(assembler.assemble_mass(element, quadrature,
                                              short_weights),
                      std::invalid_argument);
}

TEST_CASE("A kept tangent starts the later assemblies of the tangent and "
          "the residual", "[assembler]")
{
    const Basis basis = uneven();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const CellClassification<double, 2> classification =
        all_cells(CellType::inside);
    const iguana::FunctionSpace<Basis> space(basis, classification);
    const iguana::QuadratureDomain<double, 2> quadrature =
        inside_quadrature(basis, classification);
    const iguana::PoissonElement<Basis, 2> element;

    const Eigen::VectorXd source =
        Eigen::VectorXd::Zero(quadrature.num_points());
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));
    const Eigen::VectorXd values =
        Eigen::VectorXd::LinSpaced(space.num_dofs(), -1., 2.);
    const Coefficients coefficients(values);

    iguana::Assembler<Basis, 2> assembler(space, patch);
    assembler.assemble_tangent(element, quadrature, source, zero);
    const Eigen::SparseMatrix<double, Eigen::RowMajor> stiffness =
        stiffness_of(assembler);

    // Without a kept tangent, both start from zero
    assembler.start_residual(coefficients);
    assembler.start_tangent();

    REQUIRE(stiffness_of(assembler).norm() == 0.);
    REQUIRE(residual_of(assembler).norm() == 0.);

    // Kept, its product with the coefficients starts the residual, and the
    // stiffness the tangent, both after another assembly
    assembler.assemble_tangent(element, quadrature, source, zero);
    assembler.keep_tangent();
    assembler.assemble_tangent(element, quadrature, source, zero);
    assembler.start_residual(coefficients);
    assembler.start_tangent();

    const Eigen::VectorXd product = stiffness * values;

    REQUIRE((stiffness_of(assembler) - stiffness).norm() == 0.);
    REQUIRE((residual_of(assembler) - product).norm()
            <= 1e-14 * product.norm());
}

TEST_CASE("A penalty on an embedded boundary imposes a field of the space",
          "[assembler]")
{
    const Basis basis = uneven();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const iguana::FunctionSpace<Basis> space(
        basis, with_last_column(CellType::inside));

    const std::array<Eigen::RowVector2d, 4> corners = quadrilateral();
    const iguana::QuadratureBoundary<double, 2> quadrature =
        boundary_quadrature(patch, corners);
    double perimeter = 0.;

    for (std::size_t side = 0; side < 4; ++side)
        perimeter += (corners[(side + 1) % 4] - corners[side]).norm();

    const iguana::PoissonElement<Basis, 2>::U trace;
    const double penalty = 10.;
    const iguana::PenaltyCondition<Basis, 2> condition(trace, penalty);

    // The data of b . x, the points lying in parameter space, where the map
    // scales each axis by its side
    const Eigen::Vector2d b(1., -2.);
    const Eigen::VectorXd data =
        width * b(0) * quadrature.points().col(0)
        + height * b(1) * quadrature.points().col(1);

    iguana::Assembler<Basis, 2> assembler(space, patch);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));
    assembler.assemble_tangent(condition, quadrature, data, zero);
    assembler.assemble_residual(condition, quadrature, data, zero);

    // The functions sum to one, so the penalty on constants is beta times
    // the perimeter
    const Eigen::VectorXd constant =
        Eigen::VectorXd::Ones(space.dof_map().num_dofs());

    REQUIRE_THAT(constant.dot(stiffness_of(assembler) * constant),
                 WithinRel(penalty * perimeter, 1e-12));

    // With every cell inside, each function keeps its own index, and the
    // space holds b . x, which the penalty imposes consistently
    const Eigen::VectorXd u = patch.coefficients() * b;

    REQUIRE((stiffness_of(assembler) * u - load_of(assembler)).cwiseAbs()
                .maxCoeff() < 1e-12);

    REQUIRE_THROWS_AS(assembler.assemble_residual(condition, quadrature,
                                                  data.head(data.size() - 1),
                                                  zero),
                      std::invalid_argument);
}

TEST_CASE("A penalty on one component of a field of two imposes it and "
          "leaves the other free", "[assembler]")
{
    const Basis basis = uneven();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const iguana::FunctionSpace<Basis> space(basis,
                                             all_cells(CellType::inside), 2);

    const std::array<Eigen::RowVector2d, 4> corners = quadrilateral();
    const iguana::QuadratureBoundary<double, 2> quadrature =
        boundary_quadrature(patch, corners);
    double perimeter = 0.;

    for (std::size_t side = 0; side < 4; ++side)
        perimeter += (corners[(side + 1) % 4] - corners[side]).norm();

    const Component second(1);
    const double penalty = 10.;
    const iguana::PenaltyCondition<Basis, 2> condition(second, penalty);

    // The data of b . x for the second component, the points lying in
    // parameter space, where the map scales each axis by its side
    const Eigen::Vector2d b(1., -2.);
    const Eigen::VectorXd data =
        width * b(0) * quadrature.points().col(0)
        + height * b(1) * quadrature.points().col(1);

    iguana::Assembler<Basis, 2> assembler(space, patch);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));
    assembler.assemble_tangent(condition, quadrature, data, zero);
    assembler.assemble_residual(condition, quadrature, data, zero);

    const Eigen::SparseMatrix<double, Eigen::RowMajor> stiffness =
        stiffness_of(assembler);

    // The functions sum to one, so a constant second component costs beta
    // times the perimeter, while the first is not penalized at all
    const int num_functions = basis.num_functions();
    Eigen::VectorXd first_constant = Eigen::VectorXd::Zero(2 * num_functions);
    Eigen::VectorXd second_constant = first_constant;
    first_constant(Eigen::seqN(0, num_functions, 2)).setOnes();
    second_constant(Eigen::seqN(1, num_functions, 2)).setOnes();

    REQUIRE((stiffness * first_constant).norm() == 0.);
    REQUIRE_THAT(second_constant.dot(stiffness * second_constant),
                 WithinRel(penalty * perimeter, 1e-12));

    // Any first component with b . x as the second satisfies the system,
    // which imposes it consistently
    Eigen::Matrix2d a;
    a << 3., .5, b(0), b(1);
    const Eigen::VectorXd u = linear_vector_field(patch, a);

    REQUIRE((stiffness * u - load_of(assembler)).cwiseAbs().maxCoeff()
            < 1e-12);

    // The system tells PETSc which degrees of freedom are the components of
    // one function
    PetscInt block_size = 0;
    PetscInt residual_size = 0;
    check(MatGetBlockSize(assembler.tangent(), &block_size));
    check(VecGetBlockSize(assembler.residual(), &residual_size));

    REQUIRE(block_size == 2);
    REQUIRE(residual_size == 2);
}

TEST_CASE("Local matrices must match the block size of the space",
          "[assembler]")
{
    const Basis basis = uneven();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const CellClassification<double, 2> classification =
        all_cells(CellType::inside);
    const iguana::FunctionSpace<Basis> space(basis, classification, 2);
    const iguana::QuadratureDomain<double, 2> domain =
        inside_quadrature(basis, classification);
    const iguana::QuadratureBoundary<double, 2> boundary =
        boundary_quadrature(patch, quadrilateral());
    const Eigen::VectorXd ones = Eigen::VectorXd::Ones(domain.num_points());
    const Eigen::VectorXd data = Eigen::VectorXd::Ones(boundary.num_points());

    // The Poisson element and its trace have one component, so their local
    // matrices hold half the degrees of freedom of each cell, and PETSc
    // would read past their end
    const iguana::PoissonElement<Basis, 2> element;
    const iguana::PoissonElement<Basis, 2>::U trace;
    const iguana::PenaltyCondition<Basis, 2> condition(trace, 10.);

    iguana::Assembler<Basis, 2> assembler(space, patch);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));

    REQUIRE_THROWS_AS(assembler.assemble_tangent(element, domain, ones, zero),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assembler.assemble_tangent(condition, boundary, data,
                                                 zero),
                      std::invalid_argument);
}

TEST_CASE("A Neumann condition loads a trace with data along a boundary",
          "[assembler]")
{
    const Basis basis = uneven();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const iguana::FunctionSpace<Basis> space(
        basis, with_last_column(CellType::inside));

    const std::array<Eigen::RowVector2d, 4> corners = quadrilateral();
    const iguana::QuadratureBoundary<double, 2> quadrature =
        boundary_quadrature(patch, corners);

    const iguana::PoissonElement<Basis, 2>::U trace;
    const iguana::NeumannCondition<Basis, 2> condition(trace);

    // The data h = b . x, the points lying in parameter space, where the map
    // scales each axis by its side
    const Eigen::RowVector2d b(1., -2.);
    const Eigen::VectorXd data =
        width * b(0) * quadrature.points().col(0)
        + height * b(1) * quadrature.points().col(1);

    iguana::Assembler<Basis, 2> assembler(space, patch);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));
    assembler.assemble_tangent(condition, quadrature, data, zero);
    assembler.assemble_residual(condition, quadrature, data, zero);

    // The data is known, so the stiffness stays zero
    REQUIRE(stiffness_of(assembler).norm() == 0.);

    // The functions sum to one, so the load sums to the integral of b . x
    // along the boundary, linear on each side: its length times the value
    // at its midpoint
    double integral = 0.;

    for (std::size_t side = 0; side < 4; ++side) {
        const Eigen::RowVector2d& from = corners[side];
        const Eigen::RowVector2d& to = corners[(side + 1) % 4];

        integral += (to - from).norm() * (from + to).dot(b) / 2.;
    }

    REQUIRE_THAT(load_of(assembler).sum(), WithinRel(integral, 1e-12));
}

TEST_CASE("A Neumann condition on one component of a field of two loads "
          "it alone", "[assembler]")
{
    const Basis basis = uneven();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const iguana::FunctionSpace<Basis> space(basis,
                                             all_cells(CellType::inside), 2);

    const std::array<Eigen::RowVector2d, 4> corners = quadrilateral();
    const iguana::QuadratureBoundary<double, 2> quadrature =
        boundary_quadrature(patch, corners);

    const Component second(1);
    const iguana::NeumannCondition<Basis, 2> condition(second);
    const Eigen::VectorXd data = Eigen::VectorXd::Ones(quadrature.num_points());

    iguana::Assembler<Basis, 2> assembler(space, patch);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));
    assembler.assemble_tangent(condition, quadrature, data, zero);
    assembler.assemble_residual(condition, quadrature, data, zero);

    // No stiffness over the two components, and the unit data loads the
    // second alone with the perimeter, as the functions sum to one
    double perimeter = 0.;

    for (std::size_t side = 0; side < 4; ++side)
        perimeter += (corners[(side + 1) % 4] - corners[side]).norm();

    const Eigen::VectorXd load = load_of(assembler);
    const int num_functions = basis.num_functions();

    REQUIRE(stiffness_of(assembler).norm() == 0.);
    REQUIRE(load(Eigen::seqN(0, num_functions, 2)).norm() == 0.);
    REQUIRE_THAT(load(Eigen::seqN(1, num_functions, 2)).sum(),
                 WithinRel(perimeter, 1e-12));
}

TEST_CASE("A shifted penalty imposes a field of the space from its closest "
          "points", "[assembler]")
{
    const Basis basis = uneven();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const iguana::FunctionSpace<Basis> space(
        basis, with_last_column(CellType::inside));

    // The surrogate domain is the element [.4, 1.2] x [0, 2.1], inside the
    // rectangle [.3, 1.3] x [-.2, 2.2], whose sides cross no knot line
    std::vector<CellType> cell_types(6, CellType::outside);
    cell_types[1] = CellType::inside;

    const iguana::SurrogateBoundary<double, 2> surrogate(
        basis.grid(), CellClassification<double, 2>(cell_types));

    const std::array<Eigen::RowVector2d, 4> corners{
        Eigen::RowVector2d(.3, -.2), Eigen::RowVector2d(1.3, -.2),
        Eigen::RowVector2d(1.3, 2.2), Eigen::RowVector2d(.3, 2.2)};
    std::vector<iguana::Boundary<double, 2>::Face> faces;

    for (std::size_t side = 0; side < 4; ++side)
        faces.push_back(segment(corners[side], corners[(side + 1) % 4]));

    const iguana::Boundary<double, 2> boundary(faces, {1, 1, 1, 1});

    const iguana::QuadratureBoundary<double, 2> quadrature(
        surrogate, iguana::GaussLegendre<double, 1>(3));
    const iguana::BoundaryProjection<double> projection =
        iguana::project_closest_points(patch, boundary, quadrature.points());

    // The data of b . x at the closest points, the points lying in parameter
    // space, where the map scales each axis by its side
    const Eigen::Vector2d b(1., -2.);
    const Eigen::MatrixXd closest = quadrature.points() + projection.distances;
    const Eigen::VectorXd data = width * b(0) * closest.col(0)
                                 + height * b(1) * closest.col(1);

    const iguana::PoissonElement<Basis, 2>::U trace;
    const iguana::PenaltyCondition<Basis, 2> condition(trace, 10.);

    // With every cell inside, each function keeps its own index, and the
    // coefficients of b . x are b . x_i at the control points
    const Eigen::VectorXd u = patch.coefficients() * b;

    // The series of b . x from each point reaches the closest point exactly,
    // so the shifted penalty imposes it consistently
    iguana::Assembler<Basis, 2> assembler(space, patch);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));
    assembler.assemble_tangent(condition, quadrature, projection, 2, data,
                               zero);
    assembler.assemble_residual(condition, quadrature, projection, 2, data,
                                zero);

    REQUIRE((stiffness_of(assembler) * u - load_of(assembler)).cwiseAbs()
                .maxCoeff() < 1e-12);

    // Without the shift, the data is imposed a distance away from where it
    // belongs
    assembler.clear();
    assembler.assemble_tangent(condition, quadrature, data, zero);
    assembler.assemble_residual(condition, quadrature, data, zero);

    REQUIRE((stiffness_of(assembler) * u - load_of(assembler)).cwiseAbs()
                .maxCoeff() > 1e-2);
}

TEST_CASE("A shifted Nitsche condition imposes a field of the space "
          "consistently", "[assembler]")
{
    const Basis basis = uneven();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const iguana::FunctionSpace<Basis> space(
        basis, with_last_column(CellType::inside));

    // The surrogate domain is the element [.4, 1.2] x [0, 2.1], inside the
    // rectangle [.3, 1.3] x [-.2, 2.2], whose sides cross no knot line
    std::vector<CellType> cell_types(6, CellType::outside);
    cell_types[1] = CellType::inside;

    const CellClassification<double, 2> classification(cell_types);
    const iguana::SurrogateBoundary<double, 2> surrogate(basis.grid(),
                                                         classification);

    const std::array<Eigen::RowVector2d, 4> corners{
        Eigen::RowVector2d(.3, -.2), Eigen::RowVector2d(1.3, -.2),
        Eigen::RowVector2d(1.3, 2.2), Eigen::RowVector2d(.3, 2.2)};
    std::vector<iguana::Boundary<double, 2>::Face> faces;

    for (std::size_t side = 0; side < 4; ++side)
        faces.push_back(segment(corners[side], corners[(side + 1) % 4]));

    const iguana::QuadratureBoundary<double, 2> quadrature(
        surrogate, iguana::GaussLegendre<double, 1>(3));
    const iguana::BoundaryProjection<double> projection =
        iguana::project_closest_points(
            patch, iguana::Boundary<double, 2>(faces, {1, 1, 1, 1}),
            quadrature.points());

    // The data of b . x at the closest points, the points lying in parameter
    // space, where the map scales each axis by its side
    const Eigen::Vector2d b(1., -2.);
    const Eigen::MatrixXd closest = quadrature.points() + projection.distances;
    const Eigen::VectorXd data = width * b(0) * closest.col(0)
                                 + height * b(1) * closest.col(1);

    const iguana::PoissonElement<Basis, 2> element;
    const iguana::PoissonElement<Basis, 2>::U trace;
    const iguana::PoissonElement<Basis, 2>::Q flux;
    const iguana::QuadratureDomain<double, 2> cells =
        inside_quadrature(basis, classification);
    const Eigen::VectorXd source = Eigen::VectorXd::Zero(cells.num_points());

    // With every cell inside, each function keeps its own index, and the
    // coefficients of b . x are b . x_i at the control points
    const Eigen::VectorXd u = patch.coefficients() * b;
    const Eigen::VectorXd constant =
        Eigen::VectorXd::Ones(space.dof_map().num_dofs());
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));

    // b . x has no Laplacian, and the method is consistent, so it solves the
    // system of the surrogate domain whatever the penalty. Constants have no
    // flux, so only the penalty acts on them, gamma times the perimeter of
    // the element over its size
    for (const double penalty : {10., 1e3}) {
        INFO("penalty " << penalty);

        const iguana::NitscheCondition<Basis, 2> condition(trace, flux,
                                                           penalty);
        iguana::Assembler<Basis, 2> assembler(space, patch);
        assembler.assemble_tangent(element, cells, source, zero);
        assembler.assemble_tangent(condition, quadrature, projection, 2, data,
                                   zero);
        assembler.assemble_residual(condition, quadrature, projection, 2, data,
                                    zero);

        REQUIRE((stiffness_of(assembler) * u - load_of(assembler)).cwiseAbs()
                    .maxCoeff() < 1e-12 * penalty);
        REQUIRE_THAT(constant.dot(stiffness_of(assembler) * constant),
                     WithinRel(penalty * 2. * (.8 + 2.1) / std::sqrt(.8 * 2.1),
                               1e-12));
    }

    // A penalty alone leaves the flux across the surrogate boundary
    // unbalanced, however it imposes the data
    const iguana::PenaltyCondition<Basis, 2> penalty(trace, 1e3);
    iguana::Assembler<Basis, 2> assembler(space, patch);
    assembler.assemble_tangent(element, cells, source, zero);
    assembler.assemble_tangent(penalty, quadrature, projection, 2, data, zero);
    assembler.assemble_residual(penalty, quadrature, projection, 2, data,
                                zero);

    REQUIRE((stiffness_of(assembler) * u - load_of(assembler)).cwiseAbs()
                .maxCoeff() > 1e-2);

    // Unshifted and without a penalty, the skew-symmetric method adds no
    // energy: its adjoint term cancels the boundary term of the weak form
    const iguana::NitscheCondition<Basis, 2> skew(trace, flux, 0., false);
    iguana::Assembler<Basis, 2> unshifted(space, patch);
    unshifted.assemble_tangent(skew, quadrature, data, zero);
    const Eigen::MatrixXd tangent = stiffness_of(unshifted).toDense();

    REQUIRE((tangent + tangent.transpose()).cwiseAbs().maxCoeff()
            < 1e-12 * tangent.cwiseAbs().maxCoeff());

    // The symmetric method needs a penalty, the skew-symmetric one none,
    // but neither takes a negative one
    REQUIRE_THROWS_AS((iguana::NitscheCondition<Basis, 2>(trace, flux, 0.)),
                      std::invalid_argument);
    REQUIRE_NOTHROW(
        (iguana::NitscheCondition<Basis, 2>(trace, flux, 0., false)));
    REQUIRE_THROWS_AS(
        (iguana::NitscheCondition<Basis, 2>(trace, flux, -1., false)),
        std::invalid_argument);
}

TEST_CASE("A Stokes system with Nitsche conditions holds a divergence-free "
          "quadratic flow exactly, up to a constant pressure", "[assembler]")
{
    using Element = iguana::StokesStabilizedElement<Basis, 2>;

    const Basis basis = uneven();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const CellClassification<double, 2> classification =
        all_cells(CellType::inside);
    const iguana::FunctionSpace<Basis> space(basis, classification, 3);
    const iguana::QuadratureDomain<double, 2> cells =
        inside_quadrature(basis, classification);

    // The edges of the rectangle, the surrogate boundary of its cells
    const iguana::QuadratureBoundary<double, 2> edges(
        iguana::SurrogateBoundary<double, 2>(basis.grid(), classification),
        iguana::GaussLegendre<double, 1>(3));

    const double viscosity = 1.5;
    const Element element(viscosity, 3.);
    const std::array<Element::U, 2> traces{Element::U(0), Element::U(1)};
    const std::array<Element::T, 2> fluxes{Element::T(viscosity, 0),
                                           Element::T(viscosity, 1)};

    // u = (x^2, −2 x y) has no divergence, and with p = x + y the body force
    // f = −div(2μ ε(u)) + ∇p = (1 − 2μ, 1)
    Eigen::MatrixXd source(cells.num_points(), 2);
    source.col(0).setConstant(1. - 2. * viscosity);
    source.col(1).setConstant(1.);

    // The values of u along the edges, the points lying in parameter space,
    // where the map scales each axis by its side
    const Eigen::VectorXd x = width * edges.points().col(0);
    const Eigen::VectorXd y = height * edges.points().col(1);
    const std::array<Eigen::VectorXd, 2> data{x.cwiseProduct(x),
                                              -2. * x.cwiseProduct(y)};

    iguana::Assembler<Basis, 2> assembler(space, patch);

    const auto assemble = [&](Vec coefficients) {
        assembler.assemble_tangent(element, cells, source, coefficients);
        assembler.assemble_residual(element, cells, source, coefficients);

        for (std::size_t component = 0; component < 2; ++component) {
            const iguana::NitscheCondition<Basis, 2> condition(
                traces[component], fluxes[component], 40. * viscosity);

            assembler.assemble_tangent(condition, edges, data[component],
                                       coefficients);
            assembler.assemble_residual(condition, edges, data[component],
                                        coefficients);
        }
    };

    const Eigen::VectorXd exact = quadratic_flow(patch);
    assemble(Coefficients(exact));

    const Eigen::SparseMatrix<double, Eigen::RowMajor> stiffness =
        stiffness_of(assembler);

    // The method and Nitsche's conditions are consistent, the residual of
    // the momentum equation vanishing at the flow
    REQUIRE(residual_of(assembler).cwiseAbs().maxCoeff() < 1e-11);

    // With the velocity imposed all around, a constant pressure balances
    // its own flux through the boundary, so it solves the system with zero
    Eigen::VectorXd pressure = Eigen::VectorXd::Zero(exact.size());
    pressure(Eigen::seqN(2, basis.num_functions(), 3)).setOnes();

    REQUIRE((stiffness * pressure).cwiseAbs().maxCoeff() < 1e-12);

    // The components of each cell gathered in the rows of its terms
    REQUIRE(tangent_defect(assembler, space.num_dofs(), assemble) < 1e-12);
}

TEST_CASE("A Stokes system on divergence-conforming spaces holds a "
          "divergence-free quadratic flow exactly, up to a constant "
          "pressure", "[assembler]")
{
    using Element = iguana::StokesElement<Basis, 2>;

    // Each component of the velocity one degree higher along its own
    // direction than the pressure, on the elements of the patch
    const iguana::Patch<Basis, 2> patch = rectangle(uneven());
    const CellClassification<double, 2> classification =
        all_cells(CellType::inside);
    const iguana::FunctionSpace<Basis> x_velocity(cubic_by_quadratic(),
                                                  classification);
    const iguana::FunctionSpace<Basis> y_velocity(quadratic_by_cubic(),
                                                  classification);
    const iguana::FunctionSpace<Basis> pressure(uneven(), classification);
    const iguana::MixedFunctionSpace<Basis> space(
        {x_velocity, y_velocity, pressure});

    // Four points integrate the products of cubic functions exactly
    iguana::QuadratureDomain<double, 2> cells;
    cells.fill(patch.basis().grid(), classification, CellType::inside,
               iguana::GaussLegendre<double, 2>(4));

    // The edges of the rectangle, the surrogate boundary of its cells
    const iguana::QuadratureBoundary<double, 2> edges(
        iguana::SurrogateBoundary<double, 2>(patch.basis().grid(),
                                             classification),
        iguana::GaussLegendre<double, 1>(4));

    const double viscosity = 1.5;
    const Element element(viscosity);
    const std::array<Element::U, 2> traces{Element::U(0), Element::U(1)};
    const std::array<Element::T, 2> fluxes{Element::T(viscosity, 0),
                                           Element::T(viscosity, 1)};

    // u = (x^2, −2 x y) has no divergence, and with p = x + y the body force
    // f = −div(2μ ε(u)) + ∇p = (1 − 2μ, 1)
    Eigen::MatrixXd source(cells.num_points(), 2);
    source.col(0).setConstant(1. - 2. * viscosity);
    source.col(1).setConstant(1.);

    // The values of u along the edges, the points lying in parameter space,
    // where the map scales each axis by its side
    const Eigen::VectorXd x = width * edges.points().col(0);
    const Eigen::VectorXd y = height * edges.points().col(1);
    const std::array<Eigen::VectorXd, 2> data{x.cwiseProduct(x),
                                              -2. * x.cwiseProduct(y)};

    iguana::Assembler<Basis, 2> assembler(space, patch);

    const auto assemble = [&](Vec coefficients) {
        assembler.assemble_tangent(element, cells, source, coefficients);
        assembler.assemble_residual(element, cells, source, coefficients);

        for (std::size_t component = 0; component < 2; ++component) {
            const iguana::NitscheCondition<Basis, 2> condition(
                traces[component], fluxes[component], 40. * viscosity);

            assembler.assemble_tangent(condition, edges, data[component],
                                       coefficients);
            assembler.assemble_residual(condition, edges, data[component],
                                        coefficients);
        }
    };

    // The coefficients of x^2 and x y from the blossoms of each direction,
    // and those of x + y at the control points of the patch, whose basis
    // the pressure takes, one field after another
    const Basis& x_basis = x_velocity.basis();
    const Basis& y_basis = y_velocity.basis();
    Eigen::VectorXd exact(space.num_dofs());
    exact << product(width * width * squares(x_basis.grid().knots(0)),
                     Eigen::VectorXd::Ones(x_basis.axis(1).num_functions())),
        product(-2. * width * grevilles(y_basis.grid().knots(0)),
                height * grevilles(y_basis.grid().knots(1))),
        patch.coefficients() * Eigen::Vector2d(1., 1.);

    assemble(Coefficients(exact));

    const Eigen::SparseMatrix<double, Eigen::RowMajor> stiffness =
        stiffness_of(assembler);

    // The method and Nitsche's conditions are consistent, the residual of
    // the momentum equation vanishing at the flow
    REQUIRE(residual_of(assembler).cwiseAbs().maxCoeff() < 1e-11);

    // With the velocity imposed all around, a constant pressure balances
    // its own flux through the boundary, so it solves the system with zero
    Eigen::VectorXd constant = Eigen::VectorXd::Zero(space.num_dofs());
    constant.tail(pressure.num_dofs()).setOnes();

    REQUIRE((stiffness * constant).cwiseAbs().maxCoeff() < 1e-12);

    // The fields of each cell gathered one after another, as the rows of
    // its terms
    REQUIRE(tangent_defect(assembler, space.num_dofs(), assemble) < 1e-12);
}

TEST_CASE("A Stokes system on refined divergence-conforming spaces holds "
          "a linear flow exactly, its normal velocity held on the boundary",
          "[assembler]")
{
    using THB = iguana::THBSpline<double, 2>;
    using Element = iguana::StokesElement<THB, 2>;

    // Six by four quadratic elements, refined by the box of the first
    // element and then by that of the first fine one, three levels graded
    const Basis coarse(TensorGrid<double, 2>(
        {KnotVector<double>(2, {0., 0., 0., 1. / 6., 1. / 3., .5, 2. / 3.,
                                5. / 6., 1., 1., 1.}),
         KnotVector<double>(2, {0., 0., 0., .25, .5, .75, 1., 1., 1.})}));
    const iguana::HierarchicalGrid<double, 2> once = refine_admissible(
        iguana::HierarchicalGrid<double, 2>(coarse.grid()),
        std::vector<int>{0}, true);
    const iguana::HierarchicalGrid<double, 2> grid =
        refine_admissible(once, std::vector<int>{once.offset(1)}, true);
    REQUIRE(grid.num_levels() == 3);

    const iguana::Patch<THB, 2> patch = refine(rectangle(coarse), grid);
    const CellClassification<double, 2> classification(
        std::vector<CellType>(grid.num_elements(), CellType::inside));
    const iguana::FunctionSpace<THB> x_velocity(THB(grid, {3, 2}),
                                                classification);
    const iguana::FunctionSpace<THB> y_velocity(THB(grid, {2, 3}),
                                                classification);
    const iguana::FunctionSpace<THB> pressure(patch.basis(), classification);
    const iguana::MixedFunctionSpace<THB> space(
        {x_velocity, y_velocity, pressure});

    iguana::QuadratureDomain<double, 2> cells;
    cells.fill(grid, classification, CellType::inside,
               iguana::GaussLegendre<double, 2>(4));

    // u = (x, −y) has no divergence and no shear, so that its tangential
    // traction vanishes on the sides, the natural condition when only its
    // normal velocity is held, and with p = x + y the body force is (1, 1)
    const double viscosity = 1.5;
    const Element element(viscosity);
    const Eigen::MatrixXd source =
        Eigen::MatrixXd::Ones(cells.num_points(), 2);

    iguana::Assembler<THB, 2> assembler(space, patch);

    const auto assemble = [&](Vec coefficients) {
        assembler.assemble_tangent(element, cells, source, coefficients);
        assembler.assemble_residual(element, cells, source, coefficients);
    };

    // The coefficients of the flow in the coarse tensor bases, at the
    // Greville points, which the hierarchical functions preserve
    const Basis& x_coarse = x_velocity.basis().level(0);
    const Basis& y_coarse = y_velocity.basis().level(0);
    Eigen::VectorXd exact(space.num_dofs());
    exact << x_velocity.basis().coefficients(product(
                 width * grevilles(x_coarse.grid().knots(0)),
                 Eigen::VectorXd::Ones(x_coarse.axis(1).num_functions()))),
        y_velocity.basis().coefficients(product(
            Eigen::VectorXd::Ones(y_coarse.axis(0).num_functions()),
            -height * grevilles(y_coarse.grid().knots(1)))),
        patch.coefficients() * Eigen::Vector2d(1., 1.);

    // Each velocity component is held at the functions on the sides normal
    // to its direction, and the pressure at its last function
    std::vector<bool> held(static_cast<std::size_t>(space.num_dofs()));

    for (std::size_t field = 0; field < 2; ++field) {
        const Eigen::VectorXi boundary =
            space.field(field).basis().boundary_functions(field);

        for (const int function : boundary)
            held[static_cast<std::size_t>(space.offset(field) + function)] =
                true;
    }

    held.back() = true;

    std::vector<int> free;

    for (int dof = 0; dof < space.num_dofs(); ++dof) {
        if (!held[static_cast<std::size_t>(dof)])
            free.push_back(dof);
    }

    // The method is consistent: the residual at the flow vanishes but at
    // the held functions, which carry the normal traction of the sides
    assemble(Coefficients(exact));
    const Eigen::VectorXd residual = residual_of(assembler);
    const Eigen::SparseMatrix<double> stiffness = stiffness_of(assembler);

    for (const int dof : free)
        REQUIRE(std::abs(residual(dof)) < 1e-10);

    // The system with the held values solves for the flow
    assembler.clear();
    assemble(Coefficients(Eigen::VectorXd::Zero(space.num_dofs())));
    const Eigen::VectorXd load = load_of(assembler);

    const Eigen::Index num_free = std::ssize(free);
    std::vector<int> position(static_cast<std::size_t>(space.num_dofs()), -1);

    for (Eigen::Index k = 0; k < num_free; ++k)
        position[static_cast<std::size_t>(free[static_cast<std::size_t>(k)])] =
            static_cast<int>(k);

    std::vector<Eigen::Triplet<double>> triplets;

    for (int column = 0; column < stiffness.outerSize(); ++column) {
        for (Eigen::SparseMatrix<double>::InnerIterator it(stiffness, column);
             it; ++it) {
            const int row = position[static_cast<std::size_t>(it.row())];
            const int col = position[static_cast<std::size_t>(it.col())];

            if (row >= 0 && col >= 0)
                triplets.emplace_back(row, col, it.value());
        }
    }

    Eigen::SparseMatrix<double> reduced(num_free, num_free);
    reduced.setFromTriplets(triplets.begin(), triplets.end());

    Eigen::VectorXd known = exact;

    for (const int dof : free)
        known(dof) = 0.;

    const Eigen::VectorXd right = (load - stiffness * known)(free);
    Eigen::SparseLU<Eigen::SparseMatrix<double>> solver(reduced);
    REQUIRE(solver.info() == Eigen::Success);
    const Eigen::VectorXd solution = solver.solve(right);

    REQUIRE((solution - exact(free)).cwiseAbs().maxCoeff()
            < 1e-10 * exact.cwiseAbs().maxCoeff());

    // The fields of each cell gathered one after another, as the rows of
    // its terms
    REQUIRE(tangent_defect(assembler, space.num_dofs(), assemble) < 1e-12);
}

TEST_CASE("Every element on a refined space holds a linear field exactly",
          "[assembler]")
{
    using THB = iguana::THBSpline<double, 2>;

    const iguana::Patch<THB, 2> patch = refined_rectangle();
    const THB& basis = patch.basis();
    REQUIRE(basis.grid().num_levels() == 3);

    const CellClassification<double, 2> classification(std::vector<CellType>(
        static_cast<std::size_t>(basis.grid().num_elements()),
        CellType::inside));
    iguana::QuadratureDomain<double, 2> cells;
    cells.fill(basis.grid(), classification, CellType::inside,
               iguana::GaussLegendre<double, 2>(4));

    // The functions sum to one, so that the control points of the map give
    // the coefficients of every linear field: a · x + c at a · p_i + c
    const iguana::PointMatrix<double, 2>& points = patch.coefficients();
    const int num_functions = basis.num_functions();
    const Eigen::VectorXd ones = Eigen::VectorXd::Ones(num_functions);

    // The residual vanishes at the free degrees of freedom, and the system
    // with the held ones at their values solves for the field
    const auto check = [&](auto& assembler, const auto& assemble,
                           const Eigen::VectorXd& exact,
                           const std::vector<bool>& held) {
        assemble(Coefficients(exact));
        const Eigen::VectorXd residual = residual_of(assembler);

        for (std::size_t dof = 0; dof < held.size(); ++dof) {
            if (!held[dof])
                REQUIRE(std::abs(residual(static_cast<Eigen::Index>(dof)))
                        < 1e-10);
        }

        assembler.clear();
        assemble(Coefficients(Eigen::VectorXd::Zero(exact.size())));

        REQUIRE((solve_holding(assembler, exact, held) - exact)
                    .cwiseAbs().maxCoeff()
                < 1e-10 * exact.cwiseAbs().maxCoeff());
    };

    SECTION("Poisson, u = 2x − y + 1 held on every side")
    {
        const iguana::FunctionSpace<THB> space(basis, classification);
        const iguana::PoissonElement<THB, 2> element;
        const Eigen::MatrixXd source =
            Eigen::MatrixXd::Zero(cells.num_points(), 1);
        iguana::Assembler<THB, 2> assembler(space, patch);

        const auto assemble = [&](Vec coefficients) {
            assembler.assemble_tangent(element, cells, source, coefficients);
            assembler.assemble_residual(element, cells, source,
                                        coefficients);
        };

        std::vector<bool> held(static_cast<std::size_t>(num_functions));

        for (std::size_t direction = 0; direction < 2; ++direction) {
            for (const int function : basis.boundary_functions(direction))
                held[static_cast<std::size_t>(function)] = true;
        }

        check(assembler, assemble, points * Eigen::Vector2d(2., -1.) + ones,
              held);
    }

    SECTION("Elasticity, u = A x + t held on every side")
    {
        // The components of each function together
        const iguana::FunctionSpace<THB> space(basis, classification, 2);
        const iguana::ElasticityElement<THB, 2> element(1.2, .7);
        const Eigen::MatrixXd source =
            Eigen::MatrixXd::Zero(cells.num_points(), 2);
        iguana::Assembler<THB, 2> assembler(space, patch);

        const auto assemble = [&](Vec coefficients) {
            assembler.assemble_tangent(element, cells, source, coefficients);
            assembler.assemble_residual(element, cells, source,
                                        coefficients);
        };

        const Eigen::Matrix2d a{{1., -2.}, {3., .5}};
        Eigen::MatrixXd values =
            (points * a.transpose()).rowwise() + Eigen::RowVector2d(.4, -1.);
        values.transposeInPlace();
        const Eigen::VectorXd exact =
            Eigen::Map<const Eigen::VectorXd>(values.data(), values.size());

        std::vector<bool> held(static_cast<std::size_t>(2 * num_functions));

        for (std::size_t direction = 0; direction < 2; ++direction) {
            for (const int function : basis.boundary_functions(direction)) {
                held[static_cast<std::size_t>(2 * function)] = true;
                held[static_cast<std::size_t>(2 * function + 1)] = true;
            }
        }

        check(assembler, assemble, exact, held);
    }

    SECTION("Stabilized Stokes, u = (x, −y) and p = x + y, the normal "
            "velocity held")
    {
        // Equal orders, the body force (1, 1) of the pressure gradient,
        // and no shear, so that the tangential traction vanishes on the
        // sides, the natural condition
        const iguana::FunctionSpace<THB> field(basis, classification);
        const iguana::MixedFunctionSpace<THB> space({field, field, field});
        const iguana::StokesStabilizedElement<THB, 2> element(1.5, 3.);
        const Eigen::MatrixXd source =
            Eigen::MatrixXd::Ones(cells.num_points(), 2);
        iguana::Assembler<THB, 2> assembler(space, patch);

        const auto assemble = [&](Vec coefficients) {
            assembler.assemble_tangent(element, cells, source, coefficients);
            assembler.assemble_residual(element, cells, source,
                                        coefficients);
        };

        Eigen::VectorXd exact(space.num_dofs());
        exact << points.col(0), -points.col(1),
            points * Eigen::Vector2d(1., 1.);

        std::vector<bool> held(static_cast<std::size_t>(space.num_dofs()));

        for (std::size_t component = 0; component < 2; ++component) {
            for (const int function : basis.boundary_functions(component))
                held[static_cast<std::size_t>(space.offset(component)
                                              + function)] = true;
        }

        held.back() = true;
        check(assembler, assemble, exact, held);
    }
}

TEST_CASE("A test side without the pressure leaves the continuity equations "
          "alone", "[assembler]")
{
    using Element = iguana::StokesElement<Basis, 2>;

    const iguana::Patch<Basis, 2> patch = rectangle(uneven());
    const CellClassification<double, 2> classification =
        all_cells(CellType::inside);
    const iguana::FunctionSpace<Basis> x_velocity(cubic_by_quadratic(),
                                                  classification);
    const iguana::FunctionSpace<Basis> y_velocity(quadratic_by_cubic(),
                                                  classification);
    const iguana::FunctionSpace<Basis> pressure(uneven(), classification);
    const iguana::MixedFunctionSpace<Basis> space(
        {x_velocity, y_velocity, pressure});
    const int pressure_dofs = pressure.num_dofs();
    const int velocity_dofs = space.num_dofs() - pressure_dofs;

    // A boundary along the edges of the rectangle, and one across the faces
    // of the last column, where the weights of the cells jump
    const iguana::QuadratureBoundary<double, 2> edges(
        iguana::SurrogateBoundary<double, 2>(patch.basis().grid(),
                                             classification),
        iguana::GaussLegendre<double, 1>(4));
    const iguana::QuadratureSkeleton<double, 2> faces(
        patch.basis().grid(),
        iguana::jump_faces(patch.basis().grid(),
                           with_last_column(CellType::outside)),
        iguana::GaussLegendre<double, 1>(4));
    Eigen::VectorXd fractions(6);
    fractions << 1., 1., 0., 1., 1., 0.;

    const Eigen::VectorXd edge_data =
        Eigen::VectorXd::Random(edges.num_points());
    const Eigen::VectorXd face_data =
        Eigen::VectorXd::Random(faces.num_points());

    const double viscosity = 1.5;
    const std::array<Element::U, 2> traces{Element::U(0), Element::U(1)};
    const std::array<Element::T, 2> fluxes{Element::T(viscosity, 0),
                                           Element::T(viscosity, 1)};
    const std::array<Element::U, 2> test_traces{Element::U(0, false),
                                                Element::U(1, false)};
    const std::array<Element::T, 2> test_fluxes{
        Element::T(viscosity, 0, 0.), Element::T(viscosity, 1, 0.)};

    iguana::Assembler<Basis, 2> assembler(space, patch, true);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));

    for (const bool symmetric : {true, false}) {
        INFO("symmetric " << symmetric);
        const double penalty = symmetric ? 40. * viscosity : 0.;

        const auto assemble = [&](const auto& with_traces,
                                  const auto& with_fluxes, Vec coefficients) {
            for (std::size_t component = 0; component < 2; ++component) {
                const iguana::NitscheCondition<Basis, 2> edge(
                    traces[component], fluxes[component],
                    with_traces[component], with_fluxes[component], penalty,
                    symmetric);
                const iguana::SkeletonNitscheCondition<Basis, 2> face(
                    traces[component], fluxes[component],
                    with_traces[component], with_fluxes[component], penalty,
                    symmetric);

                assembler.assemble_tangent(edge, edges, edge_data,
                                           coefficients);
                assembler.assemble_residual(edge, edges, edge_data,
                                            coefficients);
                assembler.assemble_tangent(face, faces, face_data, fractions,
                                           coefficients);
                assembler.assemble_residual(face, faces, face_data, fractions,
                                            coefficients);
            }
        };

        assembler.clear();
        assemble(traces, fluxes, zero);
        const Eigen::MatrixXd full(stiffness_of(assembler));
        const Eigen::VectorXd full_load = load_of(assembler);

        assembler.clear();
        assemble(test_traces, test_fluxes, zero);
        const Eigen::MatrixXd reduced(stiffness_of(assembler));
        const Eigen::VectorXd reduced_load = load_of(assembler);

        // The momentum equations stay, the pressure of their boundary term
        // included, which consistency needs
        REQUIRE(near(reduced.topRows(velocity_dofs),
                     full.topRows(velocity_dofs)));
        REQUIRE(near(reduced_load.head(velocity_dofs),
                     full_load.head(velocity_dofs)));
        REQUIRE(reduced.topRightCorner(velocity_dofs, pressure_dofs).cwiseAbs()
                    .maxCoeff() > 0.);

        // The adjoint no longer tests the pressure functions, in the matrix
        // or in the load
        REQUIRE(full.bottomRows(pressure_dofs).cwiseAbs().maxCoeff() > 0.);
        REQUIRE(full_load.tail(pressure_dofs).cwiseAbs().maxCoeff() > 0.);
        REQUIRE(reduced.bottomRows(pressure_dofs).cwiseAbs().maxCoeff() == 0.);
        REQUIRE(reduced_load.tail(pressure_dofs).cwiseAbs().maxCoeff() == 0.);

        // The residual follows the same terms as the tangent
        REQUIRE(tangent_defect(assembler, space.num_dofs(),
                               [&](Vec coefficients) {
                                   assemble(test_traces, test_fluxes,
                                            coefficients);
                               }) < 1e-12);
    }
}

TEST_CASE("An elasticity system at rest holds the energy of linear fields and "
          "leaves rigid motions free, and a large rotation leaves no residual, "
          "in two and three dimensions", "[assembler]")
{
    check_elastic_system<2>();
    check_elastic_system<3>();
}

TEST_CASE("A ghost penalty penalizes the jumps of the highest derivatives of "
          "the space across faces", "[assembler]")
{
    const Basis basis = cubic_by_quadratic();
    const KnotVector<double>& along_x = basis.axis(0).knots();
    const KnotVector<double>& along_y = basis.axis(1).knots();
    const int count = basis.axis(0).num_functions();

    // With every cell cut, every interior face is a ghost face, and with
    // every cell inside, each function keeps its own index
    const iguana::FunctionSpace<Basis> space(basis,
                                             all_cells(CellType::inside));
    const std::vector<int> faces =
        iguana::ghost_faces(basis.grid(), all_cells(CellType::cut));

    // Four points integrate the squared jumps, of degree six along the faces
    const iguana::QuadratureSkeleton<double, 2> quadrature(
        basis.grid(), faces, iguana::GaussLegendre<double, 1>(4));

    const iguana::PoissonElement<Basis, 2>::U trace;
    const double penalty = .3;
    const iguana::SkeletonGhostPenalty<Basis, 2> ghost(trace, penalty);

    // xi^3 eta^2 is one polynomial across every face, so it has no jumps
    const Eigen::VectorXd xs = truncated_power(along_x, 0.);
    const Eigen::VectorXd ys = truncated_power(along_y, 0.);
    Eigen::VectorXd u(basis.num_functions());

    for (int function = 0; function < basis.num_functions(); ++function)
        u(function) = xs(function % count) * ys(function / count);

    // (xi - .6)_+^3 + (eta - .7)_+^2, each basis summing to one, jumps in
    // its third derivative across xi = .6, by 3! / width^3 in physical
    // space, and in its second across eta = .7, by 2 / height^2
    const Eigen::VectorXd x_kink = truncated_power(along_x, .6);
    const Eigen::VectorXd y_kink = truncated_power(along_y, .7);
    Eigen::VectorXd v(basis.num_functions());

    for (int function = 0; function < basis.num_functions(); ++function)
        v(function) = x_kink(function % count) + y_kink(function / count);

    const double x_jump = 6. / std::pow(width, 3);
    const double y_jump = 2. / std::pow(height, 2);
    double expected = 0.;

    // gamma h^5 x_jump^2 over the faces of xi = .6, between cells of width
    // .4 on either side, then gamma h^3 y_jump^2 over those of eta = .7,
    // between cells of heights .7 and .3, h being the mean of their sizes
    for (const double span : {.7, .3}) {
        const double size = std::sqrt(width * .4 * height * span);
        expected += penalty * std::pow(size, 5) * x_jump * x_jump * height
                    * span;
    }

    for (const double span : {.2, .4, .4}) {
        const double size = (std::sqrt(width * span * height * .7)
                             + std::sqrt(width * span * height * .3)) / 2.;
        expected += penalty * std::pow(size, 3) * y_jump * y_jump * width
                    * span;
    }

    // The penalty reads the degrees of the space, not of the patch: on the
    // quadratic rectangle, the same map, the third derivatives along the
    // first direction still jump, scaled by h^5
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));

    for (const iguana::Patch<Basis, 2>& patch :
         {rectangle(basis), rectangle(uneven())}) {
        iguana::Assembler<Basis, 2> assembler(space, patch, true);
        const Eigen::Index entries = stiffness_of(assembler).nonZeros();
        assembler.assemble_tangent(ghost, quadrature, zero);

        // The faces were coupled beforehand, so the pattern holds
        REQUIRE(stiffness_of(assembler).nonZeros() == entries);

        const Eigen::SparseMatrix<double, Eigen::RowMajor> stiffness =
            stiffness_of(assembler);

        REQUIRE((stiffness * u).cwiseAbs().maxCoeff() < 1e-12);
        REQUIRE_THAT(v.dot(stiffness * v), WithinRel(expected, 1e-12));
    }
}

TEST_CASE("A ghost penalty on a refined patch holds a polynomial and "
          "penalizes the jumps where the grid stays coarse as on the "
          "coarse patch", "[assembler]")
{
    using THB = iguana::THBSpline<double, 2>;

    const iguana::Patch<THB, 2> patch = refined_rectangle();
    const THB& basis = patch.basis();
    const iguana::Patch<Basis, 2> coarse = rectangle(basis.level(0));

    // Every element inside, and every interior face a ghost face, those
    // between a coarse and a fine element included
    const auto every = [](int count, CellType type) {
        return CellClassification<double, 2>(
            std::vector<CellType>(static_cast<std::size_t>(count), type));
    };
    const int num_elements = basis.grid().num_elements();
    const int num_coarse = coarse.basis().grid().num_elements();
    const iguana::FunctionSpace<THB> space(
        basis, every(num_elements, CellType::inside));
    const iguana::FunctionSpace<Basis> coarse_space(
        coarse.basis(), every(num_coarse, CellType::inside));
    const iguana::QuadratureSkeleton<double, 2> faces(
        basis.grid(),
        iguana::ghost_faces(basis.grid(), every(num_elements, CellType::cut)),
        iguana::GaussLegendre<double, 1>(3));
    const iguana::QuadratureSkeleton<double, 2> coarse_faces(
        coarse.basis().grid(),
        iguana::ghost_faces(coarse.basis().grid(),
                            every(num_coarse, CellType::cut)),
        iguana::GaussLegendre<double, 1>(3));

    // xi^2 eta^2, one polynomial across every face, and (xi - 5/6)_+^2,
    // whose second derivative jumps across the last knot line of the first
    // direction alone, all of whose faces lie between coarse elements
    const KnotVector<double>& along_x = coarse.basis().axis(0).knots();
    const KnotVector<double>& along_y = coarse.basis().axis(1).knots();
    const int count = coarse.basis().axis(0).num_functions();
    const Eigen::VectorXd xs = truncated_power(along_x, 0.);
    const Eigen::VectorXd ys = truncated_power(along_y, 0.);
    const Eigen::VectorXd kink = truncated_power(along_x, 5. / 6.);
    Eigen::MatrixXd splines(coarse.basis().num_functions(), 2);

    for (int function = 0; function < splines.rows(); ++function) {
        splines(function, 0) = xs(function % count) * ys(function / count);
        splines(function, 1) = kink(function % count);
    }

    for (int face = 0; face < basis.grid().num_faces(); ++face) {
        if (basis.grid().face_start(face)[0] == 5. / 6.) {
            for (const int element : basis.grid().face_elements(face))
                REQUIRE(basis.grid().level_of(element) == 0);
        }
    }

    const Eigen::MatrixXd coefficients = basis.coefficients(splines);
    const iguana::PoissonElement<THB, 2>::U trace;
    const iguana::PoissonElement<Basis, 2>::U coarse_trace;
    const iguana::SkeletonGhostPenalty<THB, 2> ghost(trace, .3);
    const iguana::SkeletonGhostPenalty<Basis, 2> coarse_ghost(coarse_trace,
                                                              .3);

    iguana::Assembler<THB, 2> assembler(space, patch, true);
    const Eigen::Index entries = stiffness_of(assembler).nonZeros();
    assembler.assemble_tangent(
        ghost, faces,
        Coefficients(Eigen::VectorXd::Zero(space.num_dofs())));
    iguana::Assembler<Basis, 2> coarse_assembler(coarse_space, coarse, true);
    coarse_assembler.assemble_tangent(
        coarse_ghost, coarse_faces,
        Coefficients(Eigen::VectorXd::Zero(coarse_space.num_dofs())));

    // The coarse-fine faces were coupled beforehand, so the pattern holds
    REQUIRE(stiffness_of(assembler).nonZeros() == entries);

    const Eigen::SparseMatrix<double, Eigen::RowMajor> stiffness =
        stiffness_of(assembler);
    const Eigen::SparseMatrix<double, Eigen::RowMajor> coarse_stiffness =
        stiffness_of(coarse_assembler);
    const Eigen::VectorXd u = coefficients.col(0);
    const Eigen::VectorXd v = coefficients.col(1);
    const Eigen::VectorXd coarse_v = splines.col(1);

    REQUIRE((stiffness * u).cwiseAbs().maxCoeff() < 1e-12);
    REQUIRE_THAT(v.dot(stiffness * v),
                 WithinRel(coarse_v.dot(coarse_stiffness * coarse_v), 1e-12));
}

TEST_CASE("A volume ghost penalty is the face one on equal cells of "
          "maximal continuity", "[assembler]")
{
    // Cubic along both directions over two by three equal spans, unit
    // squares on the rectangle two by three
    const Basis basis(TensorGrid<double, 2>(
        {KnotVector<double>(3, {0., 0., 0., 0., .5, 1., 1., 1., 1.}),
         KnotVector<double>(3, {0., 0., 0., 0., 1. / 3., 2. / 3., 1., 1., 1.,
                                1.})}));
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const CellClassification<double, 2> cut(
        std::vector<CellType>(6, CellType::cut));
    const iguana::FunctionSpace<Basis> space(
        basis, CellClassification<double, 2>(
                   std::vector<CellType>(6, CellType::inside)));

    // Four points integrate the squared differences of cubic polynomials,
    // along a face and over a cell
    const iguana::QuadratureSkeleton<double, 2> faces(
        basis.grid(), iguana::ghost_faces(basis.grid(), cut),
        iguana::GaussLegendre<double, 1>(4));
    iguana::QuadratureDomain<double, 2> cells;
    cells.fill(basis.grid(), cut, CellType::cut,
               iguana::GaussLegendre<double, 2>(4));

    // The difference of the polynomials of two cells of side h across a
    // face, [[d^p u]] (x - x_F)^p / p!, integrated over both cells and
    // scaled by h^-2, gives the jump over the face scaled by
    // 2 h^(2p - 1) / ((p!)^2 (2p + 1)), the factor of the normalized face
    // penalty of twice the penalty
    const iguana::PoissonElement<Basis, 2>::U trace;
    const double penalty = .3;
    const iguana::VolumeGhostPenalty<Basis, 2> volume(trace, penalty);
    const iguana::SkeletonGhostPenalty<Basis, 2> face(
        trace, 2. * penalty / (36. * 7.));
    const iguana::SkeletonGhostPenalty<Basis, 2> normalized(
        trace, 2. * penalty, 0, true);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));

    iguana::Assembler<Basis, 2> by_volume(space, patch, true);
    by_volume.assemble_tangent(volume, faces, cells, zero);
    const Eigen::MatrixXd computed = Eigen::MatrixXd(stiffness_of(by_volume));

    for (const auto& ghost : {std::cref(face), std::cref(normalized)}) {
        iguana::Assembler<Basis, 2> by_face(space, patch, true);
        by_face.assemble_tangent(ghost.get(), faces, zero);
        const Eigen::MatrixXd expected =
            Eigen::MatrixXd(stiffness_of(by_face));

        REQUIRE((computed - expected).cwiseAbs().maxCoeff()
                < 1e-12 * expected.cwiseAbs().maxCoeff());
    }
}

TEST_CASE("A volume ghost penalty extends a field of any continuity",
          "[assembler]")
{
    // Quadratic along both directions, continuous only across xi = .5,
    // where the knot repeats
    const Basis basis(TensorGrid<double, 2>(
        {KnotVector<double>(2, {0., 0., 0., .5, .5, 1., 1., 1.}),
         KnotVector<double>(2, {0., 0., 0., .5, 1., 1., 1.})}));
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const CellClassification<double, 2> cut(
        std::vector<CellType>(4, CellType::cut));
    const iguana::FunctionSpace<Basis> space(
        basis, CellClassification<double, 2>(
                   std::vector<CellType>(4, CellType::inside)));

    const iguana::QuadratureSkeleton<double, 2> faces(
        basis.grid(), iguana::ghost_faces(basis.grid(), cut),
        iguana::GaussLegendre<double, 1>(3));
    iguana::QuadratureDomain<double, 2> cells;
    cells.fill(basis.grid(), cut, CellType::cut,
               iguana::GaussLegendre<double, 2>(3));

    const iguana::PoissonElement<Basis, 2>::U trace;
    const iguana::VolumeGhostPenalty<Basis, 2> ghost(trace, .3);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));
    iguana::Assembler<Basis, 2> assembler(space, patch, true);
    assembler.assemble_tangent(ghost, faces, cells, zero);
    const Eigen::SparseMatrix<double, Eigen::RowMajor> stiffness =
        stiffness_of(assembler);

    // xi eta, at the products of the Greville abscissae, is one polynomial
    // across every face, which costs nothing
    const KnotVector<double>& along_x = basis.axis(0).knots();
    const KnotVector<double>& along_y = basis.axis(1).knots();
    const int count = basis.axis(0).num_functions();
    Eigen::VectorXd u(basis.num_functions());

    for (int function = 0; function < basis.num_functions(); ++function)
        u(function) = greville(along_x, function % count)
                      * greville(along_y, function / count);

    REQUIRE((stiffness * u).cwiseAbs().maxCoeff()
            < 1e-12 * stiffness.diagonal().maxCoeff());

    // The function of the double knot, at its peak there, has a kink
    // across xi = .5, which the penalty sees
    Eigen::VectorXd v = Eigen::VectorXd::Zero(basis.num_functions());
    v(2) = 1.;

    REQUIRE(v.dot(stiffness * v) > 1e-3 * stiffness.diagonal().maxCoeff());
}

TEST_CASE("A ghost penalty needs coupled faces and an affine B-spline patch",
          "[assembler]")
{
    const Basis basis = cubic_by_quadratic();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const iguana::FunctionSpace<Basis> space(basis,
                                             all_cells(CellType::inside));
    const iguana::QuadratureSkeleton<double, 2> quadrature(
        basis.grid(),
        iguana::ghost_faces(basis.grid(), all_cells(CellType::cut)),
        iguana::GaussLegendre<double, 1>(4));

    const iguana::PoissonElement<Basis, 2>::U trace;
    const iguana::SkeletonGhostPenalty<Basis, 2> ghost(trace, 1.);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));

    REQUIRE_THROWS_AS((iguana::SkeletonGhostPenalty<Basis, 2>(trace, 0.)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((iguana::SkeletonGhostPenalty<Basis, 2>(trace, 1., -1)),
                      std::invalid_argument);

    // Faces left out of the pattern
    iguana::Assembler<Basis, 2> uncoupled(space, patch);

    REQUIRE_THROWS_AS(uncoupled.assemble_tangent(ghost, quadrature, zero),
                      std::invalid_argument);

    // A control point moved off the rectangle bends the map
    iguana::PointMatrix<double, 2> bent = patch.coefficients();
    bent(7, 1) += .1;
    const iguana::Patch<Basis, 2> curved(basis, bent);
    iguana::Assembler<Basis, 2> on_curved(space, curved, true);

    REQUIRE_THROWS_AS(on_curved.assemble_tangent(ghost, quadrature, zero),
                      std::invalid_argument);

    // A NURBS patch, affine with unit weights
    using Rational = iguana::TensorNURBS<double, 2>;
    const Rational rational(basis,
                            Eigen::VectorXd::Ones(basis.num_functions()));
    const iguana::Patch<Rational, 2> rational_patch(rational,
                                                    patch.coefficients());
    const iguana::FunctionSpace<Rational> rational_space(
        rational, all_cells(CellType::inside));
    const iguana::PoissonElement<Rational, 2>::U rational_trace;
    const iguana::SkeletonGhostPenalty<Rational, 2> rational_ghost(
        rational_trace, 1.);
    iguana::Assembler<Rational, 2> on_rational(rational_space, rational_patch,
                                               true);

    REQUIRE_THROWS_AS(on_rational.assemble_tangent(rational_ghost, quadrature,
                                                   zero),
                      std::invalid_argument);
}

TEST_CASE("A mixed ghost penalty pairs the jumps of the divergence of the "
          "velocity and of the pressure across faces", "[assembler]")
{
    // A divergence-conforming space on the elements of the patch, every cell
    // inside, so that each function keeps its own index
    const iguana::Patch<Basis, 2> patch = rectangle(uneven());
    const CellClassification<double, 2> classification =
        all_cells(CellType::inside);
    const iguana::FunctionSpace<Basis> x_velocity(cubic_by_quadratic(),
                                                  classification);
    const iguana::FunctionSpace<Basis> y_velocity(quadratic_by_cubic(),
                                                  classification);
    const iguana::FunctionSpace<Basis> pressure(uneven(), classification);
    const iguana::MixedFunctionSpace<Basis> space(
        {x_velocity, y_velocity, pressure});

    // With every cell cut, every interior face is a ghost face, and four
    // points integrate the products of the jumps, of degree four along them
    const iguana::QuadratureSkeleton<double, 2> quadrature(
        patch.basis().grid(),
        iguana::ghost_faces(patch.basis().grid(), all_cells(CellType::cut)),
        iguana::GaussLegendre<double, 1>(4));

    const double penalty = .3;
    const iguana::SkeletonMixedGhostPenalty<Basis, 2> ghost(penalty);
    iguana::Assembler<Basis, 2> assembler(space, patch, true);
    const Eigen::Index entries = stiffness_of(assembler).nonZeros();

    const auto assemble = [&](Vec coefficients) {
        assembler.assemble_tangent(ghost, quadrature, coefficients);
        assembler.assemble_residual(ghost, quadrature, coefficients);
    };

    assemble(Coefficients(Eigen::VectorXd::Zero(space.num_dofs())));

    // The faces were coupled beforehand, so the pattern holds
    REQUIRE(stiffness_of(assembler).nonZeros() == entries);

    const Eigen::SparseMatrix<double, Eigen::RowMajor> stiffness =
        stiffness_of(assembler);

    const KnotVector<double>& x_along_x = x_velocity.basis().grid().knots(0);
    const KnotVector<double>& y_along_x = y_velocity.basis().grid().knots(0);
    const KnotVector<double>& y_along_y = y_velocity.basis().grid().knots(1);
    const KnotVector<double>& p_along_x = pressure.basis().grid().knots(0);
    const KnotVector<double>& p_along_y = pressure.basis().grid().knots(1);
    const Eigen::VectorXd x_ones =
        Eigen::VectorXd::Ones(x_velocity.basis().axis(1).num_functions());
    const Eigen::VectorXd p_x_ones =
        Eigen::VectorXd::Ones(pressure.basis().axis(0).num_functions());
    const Eigen::VectorXd p_y_ones =
        Eigen::VectorXd::Ones(pressure.basis().axis(1).num_functions());

    // u = ((x − a)_+^3, −3 (x − a)_+^2 y), with a = .6 width, has no
    // divergence, though the derivatives of each component jump across
    // x = a, and the pressure x^2 is one polynomial, so neither jumps
    Eigen::VectorXd flow(space.num_dofs());
    flow << std::pow(width, 3)
                * product(truncated_power(x_along_x, .6), x_ones),
        -3. * width * width * height
            * product(truncated_power(y_along_x, .6), grevilles(y_along_y)),
        width * width * product(squares(p_along_x), p_y_ones);

    REQUIRE((stiffness * flow).cwiseAbs().maxCoeff() < 1e-12);

    // (xi − .6)_+^3 along x alone, whose divergence jumps in its second
    // derivative across xi = .6, by 3! / width^3 in physical space, and
    // the pressure (xi − .6)_+^2 + (eta − .7)_+^2, whose second derivative
    // across that line jumps by 2 / width^2
    Eigen::VectorXd kinks = Eigen::VectorXd::Zero(space.num_dofs());
    kinks.head(x_velocity.num_dofs()) =
        product(truncated_power(x_along_x, .6), x_ones);
    kinks.tail(pressure.num_dofs()) =
        product(truncated_power(p_along_x, .6), p_y_ones)
        + product(p_x_ones, truncated_power(p_along_y, .7));

    // − 2 β h^5 times the product of the jumps over the faces of xi = .6,
    // between cells of width .4 on either side, h the mean of their sizes;
    // across eta = .7 the divergence has no jump
    const double divergence_jump = 6. / std::pow(width, 3);
    const double pressure_jump = 2. / std::pow(width, 2);
    double expected = 0.;

    for (const double span : {.7, .3}) {
        const double size = std::sqrt(width * .4 * height * span);
        expected -= 2. * penalty * std::pow(size, 5) * divergence_jump
                    * pressure_jump * height * span;
    }

    REQUIRE_THAT(kinks.dot(stiffness * kinks), WithinRel(expected, 1e-12));

    // The fields of each cell gathered one after another, as the rows of
    // the penalty
    REQUIRE(tangent_defect(assembler, space.num_dofs(), assemble) < 1e-12);
}

TEST_CASE("A mixed ghost penalty needs coupled faces, an affine B-spline "
          "patch with a diagonal map and the simple fields of a fluid",
          "[assembler]")
{
    using Penalty = iguana::SkeletonMixedGhostPenalty<Basis, 2>;

    const iguana::Patch<Basis, 2> patch = rectangle(uneven());
    const CellClassification<double, 2> classification =
        all_cells(CellType::inside);
    const iguana::FunctionSpace<Basis> x_velocity(cubic_by_quadratic(),
                                                  classification);
    const iguana::FunctionSpace<Basis> y_velocity(quadratic_by_cubic(),
                                                  classification);
    const iguana::FunctionSpace<Basis> pressure(uneven(), classification);
    const iguana::MixedFunctionSpace<Basis> space(
        {x_velocity, y_velocity, pressure});
    const iguana::QuadratureSkeleton<double, 2> quadrature(
        patch.basis().grid(),
        iguana::ghost_faces(patch.basis().grid(), all_cells(CellType::cut)),
        iguana::GaussLegendre<double, 1>(4));

    const Penalty ghost(1.);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));

    REQUIRE_THROWS_AS(Penalty(0.), std::invalid_argument);

    // Faces left out of the pattern
    iguana::Assembler<Basis, 2> uncoupled(space, patch);

    REQUIRE_THROWS_AS(uncoupled.assemble_tangent(ghost, quadrature, zero),
                      std::invalid_argument);

    // A shear keeps the map affine, but mixes the directions of the patch
    // in the divergence
    iguana::PointMatrix<double, 2> sheared = patch.coefficients();
    sheared.col(0) += .5 * sheared.col(1);
    const iguana::Patch<Basis, 2> sheared_patch(patch.basis(), sheared);
    iguana::Assembler<Basis, 2> on_sheared(space, sheared_patch, true);

    REQUIRE_THROWS_AS(on_sheared.assemble_tangent(ghost, quadrature, zero),
                      std::invalid_argument);

    // The velocity and the pressure as one field of three components
    const iguana::FunctionSpace<Basis> blocked(uneven(), classification, 3);
    iguana::Assembler<Basis, 2> on_blocked(blocked, patch, true);
    const Coefficients blocked_zero(Eigen::VectorXd::Zero(blocked.num_dofs()));

    REQUIRE_THROWS_AS(on_blocked.assemble_tangent(ghost, quadrature,
                                                  blocked_zero),
                      std::invalid_argument);

    // A repeated knot of the velocity, across which lower derivatives of
    // the divergence jump too
    const Basis repeated(TensorGrid<double, 2>(
        {KnotVector<double>(3, {0., 0., 0., 0., .2, .6, .6, 1., 1., 1., 1.}),
         KnotVector<double>(2, {0., 0., 0., .7, 1., 1., 1.})}));
    const iguana::FunctionSpace<Basis> repeated_velocity(repeated,
                                                         classification);
    const iguana::MixedFunctionSpace<Basis> repeated_space(
        {repeated_velocity, y_velocity, pressure});
    iguana::Assembler<Basis, 2> on_repeated(repeated_space, patch, true);
    const Coefficients repeated_zero(
        Eigen::VectorXd::Zero(repeated_space.num_dofs()));

    REQUIRE_THROWS_AS(on_repeated.assemble_tangent(ghost, quadrature,
                                                   repeated_zero),
                      std::invalid_argument);

    // A NURBS patch, affine with unit weights
    using Rational = iguana::TensorNURBS<double, 2>;
    const auto rational = [](const Basis& basis) {
        return Rational(basis, Eigen::VectorXd::Ones(basis.num_functions()));
    };
    const iguana::Patch<Rational, 2> rational_patch(rational(uneven()),
                                                    patch.coefficients());
    const iguana::FunctionSpace<Rational> rational_x(
        rational(cubic_by_quadratic()), classification);
    const iguana::FunctionSpace<Rational> rational_y(
        rational(quadratic_by_cubic()), classification);
    const iguana::FunctionSpace<Rational> rational_p(rational(uneven()),
                                                     classification);
    const iguana::MixedFunctionSpace<Rational> rational_space(
        {rational_x, rational_y, rational_p});
    iguana::Assembler<Rational, 2> on_rational(rational_space, rational_patch,
                                               true);
    const iguana::SkeletonMixedGhostPenalty<Rational, 2> rational_ghost(1.);

    REQUIRE_THROWS_AS(on_rational.assemble_tangent(rational_ghost, quadrature,
                                                   zero),
                      std::invalid_argument);
}

TEST_CASE("Skeleton Nitsche conditions with binary weights are Nitsche "
          "conditions on the surrogate boundary", "[assembler]")
{
    const Basis basis = five_by_five();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const iguana::Boundary<double, 2> boundary = inner_quadrilateral();
    const int count = basis.grid().num_elements();

    // Weights of one on the inside cells and zero elsewhere, on a space
    // that keeps every function
    const Eigen::VectorXd fractions =
        iguana::volume_fractions(patch, boundary);
    std::vector<CellType> cell_types(static_cast<std::size_t>(count));
    Eigen::VectorXd cell_weights(count);

    for (int cell = 0; cell < count; ++cell) {
        const bool inside = fractions(cell) == 1.;
        cell_types[static_cast<std::size_t>(cell)] =
            inside ? CellType::inside : CellType::outside;
        cell_weights(cell) = inside ? 1. : 0.;
    }

    const CellClassification<double, 2> classification(cell_types);
    const iguana::FunctionSpace<Basis> space(
        basis, CellClassification<double, 2>(
                   std::vector<CellType>(cell_types.size(),
                                         CellType::inside)));

    const iguana::QuadratureBoundary<double, 2> surrogate(
        iguana::SurrogateBoundary<double, 2>(basis.grid(), classification),
        iguana::GaussLegendre<double, 1>(3));
    const iguana::BoundaryProjection<double> to_surrogate =
        iguana::project_closest_points(patch, boundary, surrogate.points());

    const iguana::QuadratureSkeleton<double, 2> faces(
        basis.grid(), iguana::jump_faces(basis.grid(), classification),
        iguana::GaussLegendre<double, 1>(3));
    const iguana::BoundaryProjection<double> to_faces =
        iguana::project_closest_points(patch, boundary, faces.points());

    const iguana::PoissonElement<Basis, 2>::U trace;
    const iguana::PoissonElement<Basis, 2>::Q flux;
    const Eigen::Vector2d b(1., -2.);

    const Eigen::VectorXd surrogate_data =
        linear_data(surrogate.points(), to_surrogate, b);
    const Eigen::VectorXd face_data =
        linear_data(faces.points(), to_faces, b);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));

    // The symmetric method with a penalty, and the skew-symmetric one
    // without
    for (const bool symmetric : {true, false}) {
        INFO("symmetric " << symmetric);
        const double penalty = symmetric ? 40. : 0.;
        const iguana::NitscheCondition<Basis, 2> nitsche(trace, flux, penalty,
                                                         symmetric);
        const iguana::SkeletonNitscheCondition<Basis, 2> face(
            trace, flux, penalty, symmetric);

        iguana::Assembler<Basis, 2> on_surrogate(space, patch, true);
        on_surrogate.assemble_tangent(nitsche, surrogate, to_surrogate, 2,
                                      surrogate_data, zero);
        on_surrogate.assemble_residual(nitsche, surrogate, to_surrogate, 2,
                                       surrogate_data, zero);

        iguana::Assembler<Basis, 2> on_faces(space, patch, true);
        on_faces.assemble_tangent(face, faces, to_faces, 2, face_data,
                                  cell_weights, zero);
        on_faces.assemble_residual(face, faces, to_faces, 2, face_data,
                                   cell_weights, zero);

        // The jump selects the inside cell of every face of the surrogate
        // boundary, whichever side it lies on, and with it its normal
        const Eigen::MatrixXd stiffness =
            stiffness_of(on_surrogate).toDense();
        const Eigen::MatrixXd difference =
            (stiffness_of(on_surrogate) - stiffness_of(on_faces)).toDense();
        const Eigen::VectorXd load = load_of(on_surrogate);

        REQUIRE(difference.cwiseAbs().maxCoeff()
                < 1e-12 * stiffness.cwiseAbs().maxCoeff());
        REQUIRE((load - load_of(on_faces)).cwiseAbs().maxCoeff()
                < 1e-12 * load.cwiseAbs().maxCoeff());
    }
}

TEST_CASE("A linear field solves the weighted problem with Nitsche "
          "conditions on faces", "[assembler]")
{
    const Basis basis = five_by_five();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const iguana::Boundary<double, 2> boundary = inner_quadrilateral();
    const int count = basis.grid().num_elements();

    // The volume fractions weigh the cells, of a space that keeps every
    // function and a quadrature over every cell
    const Eigen::VectorXd fractions =
        iguana::volume_fractions(patch, boundary);
    const CellClassification<double, 2> classification(
        iguana::cell_types(fractions));
    const iguana::FunctionSpace<Basis> space(
        basis, CellClassification<double, 2>(std::vector<CellType>(
                   static_cast<std::size_t>(count), CellType::inside)));

    iguana::QuadratureDomain<double, 2> cells;

    for (const CellType type :
         {CellType::inside, CellType::cut, CellType::outside})
        cells.fill(basis.grid(), classification, type,
                   iguana::GaussLegendre<double, 2>(3));

    const iguana::QuadratureSkeleton<double, 2> faces(
        basis.grid(), iguana::jump_faces(basis.grid(), classification),
        iguana::GaussLegendre<double, 1>(3));
    const iguana::BoundaryProjection<double> projection =
        iguana::project_closest_points(patch, boundary, faces.points());

    const iguana::QuadratureSkeleton<double, 2> ghost_faces(
        basis.grid(), iguana::ghost_faces(basis.grid(), classification),
        iguana::GaussLegendre<double, 1>(3));

    const iguana::PoissonElement<Basis, 2> element;
    const iguana::PoissonElement<Basis, 2>::U trace;
    const iguana::PoissonElement<Basis, 2>::Q flux;
    const iguana::SkeletonGhostPenalty<Basis, 2> ghost(trace, .1);
    const Eigen::Vector2d b(1., -2.);

    const Eigen::VectorXd source = Eigen::VectorXd::Zero(cells.num_points());
    const Eigen::VectorXd data = linear_data(faces.points(), projection, b);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));

    // With every cell inside, each function keeps its own index
    const Eigen::VectorXd u = patch.coefficients() * b;

    // The symmetric method with a penalty, and the skew-symmetric one
    // without
    for (const bool symmetric : {true, false}) {
        INFO("symmetric " << symmetric);
        const iguana::SkeletonNitscheCondition<Basis, 2> face(
            trace, flux, symmetric ? 40. : 0., symmetric);

        iguana::Assembler<Basis, 2> assembler(space, patch, true);
        assembler.assemble_tangent(element, cells, source, fractions, zero);
        assembler.assemble_residual(element, cells, source, fractions, zero);
        assembler.assemble_tangent(face, faces, projection, 2, data,
                                   fractions, zero);
        assembler.assemble_residual(face, faces, projection, 2, data,
                                    fractions, zero);
        assembler.assemble_tangent(ghost, ghost_faces, zero);

        // Cell by cell, the weighted volume terms of b . x leave the jumps
        // of the weights times its flux on the faces, which the condition
        // cancels, and its expansions reach the data exactly
        REQUIRE((stiffness_of(assembler) * u - load_of(assembler)).cwiseAbs()
                    .maxCoeff()
                < 1e-12 * load_of(assembler).cwiseAbs().maxCoeff());
    }
}

TEST_CASE("A linear field solves the weighted problem with Nitsche "
          "conditions on the faces of a refined patch", "[assembler]")
{
    using THB = iguana::THBSpline<double, 2>;

    // The grid of five by five refined around the cells the quadrilateral
    // cuts, so that its faces lie between fine cells and the ghost faces
    // between fine and coarse ones too
    const iguana::Patch<Basis, 2> coarse = rectangle(five_by_five());
    const iguana::Boundary<double, 2> boundary = inner_quadrilateral();
    const Eigen::VectorXd coarse_fractions =
        iguana::volume_fractions(coarse, boundary);
    std::vector<int> cut;

    for (Eigen::Index cell = 0; cell < coarse_fractions.size(); ++cell) {
        if (coarse_fractions(cell) > 0. && coarse_fractions(cell) < 1.)
            cut.push_back(static_cast<int>(cell));
    }

    const iguana::Patch<THB, 2> patch = refine(
        coarse, refine_admissible(iguana::HierarchicalGrid<double, 2>(
                                      coarse.basis().grid()),
                                  cut, true));
    const iguana::HierarchicalGrid<double, 2>& grid = patch.basis().grid();
    REQUIRE(grid.num_levels() == 2);

    const Eigen::VectorXd fractions =
        iguana::volume_fractions(patch, boundary);
    const CellClassification<double, 2> classification(
        iguana::cell_types(fractions));
    const iguana::FunctionSpace<THB> space(
        patch.basis(), CellClassification<double, 2>(std::vector<CellType>(
                           static_cast<std::size_t>(grid.num_elements()),
                           CellType::inside)));

    iguana::QuadratureDomain<double, 2> cells;

    for (const CellType type :
         {CellType::inside, CellType::cut, CellType::outside})
        cells.fill(grid, classification, type,
                   iguana::GaussLegendre<double, 2>(3));

    const iguana::QuadratureSkeleton<double, 2> faces(
        grid, iguana::jump_faces(grid, classification),
        iguana::GaussLegendre<double, 1>(3));
    const iguana::BoundaryProjection<double> projection =
        iguana::project_closest_points(patch, boundary, faces.points());
    const std::vector<int> selected =
        iguana::ghost_faces(grid, classification);
    const iguana::QuadratureSkeleton<double, 2> ghost_faces(
        grid, selected, iguana::GaussLegendre<double, 1>(3));

    REQUIRE(std::ranges::any_of(selected, [&grid](int face) {
        const std::array<int, 2> elements = grid.face_elements(face);
        return grid.level_of(elements[0]) != grid.level_of(elements[1]);
    }));

    const iguana::PoissonElement<THB, 2> element;
    const iguana::PoissonElement<THB, 2>::U trace;
    const iguana::PoissonElement<THB, 2>::Q flux;
    const iguana::SkeletonGhostPenalty<THB, 2> ghost(trace, .1);
    const iguana::SkeletonNitscheCondition<THB, 2> face(trace, flux, 40.,
                                                        true);
    const Eigen::Vector2d b(1., -2.);

    const Eigen::VectorXd source = Eigen::VectorXd::Zero(cells.num_points());
    const Eigen::VectorXd data = linear_data(faces.points(), projection, b);
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));

    // The functions sum to one, so the control points give b . x
    const Eigen::VectorXd u = patch.coefficients() * b;

    iguana::Assembler<THB, 2> assembler(space, patch, true);
    assembler.assemble_tangent(element, cells, source, fractions, zero);
    assembler.assemble_residual(element, cells, source, fractions, zero);
    assembler.assemble_tangent(face, faces, projection, 2, data, fractions,
                               zero);
    assembler.assemble_residual(face, faces, projection, 2, data, fractions,
                                zero);
    assembler.assemble_tangent(ghost, ghost_faces, zero);

    REQUIRE((stiffness_of(assembler) * u - load_of(assembler)).cwiseAbs()
                .maxCoeff()
            < 1e-12 * load_of(assembler).cwiseAbs().maxCoeff());
}

TEST_CASE("A ghost penalty takes extra powers of the size of the cells, "
          "either sign and a normalization by the degree", "[assembler]")
{
    // Cells of one size h, of sides .4 and .6 in physical space
    const Basis basis = five_by_five();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const std::vector<CellType> types(25, CellType::inside);
    const iguana::FunctionSpace<Basis> space(
        basis, CellClassification<double, 2>(types));
    const iguana::QuadratureSkeleton<double, 2> quadrature(
        basis.grid(),
        iguana::ghost_faces(basis.grid(),
                            CellClassification<double, 2>(
                                std::vector<CellType>(25, CellType::cut))),
        iguana::GaussLegendre<double, 1>(3));
    const iguana::PoissonElement<Basis, 2>::U trace;
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));

    const auto stiffness = [&](double penalty, int scaling,
                               bool normalized) {
        const iguana::SkeletonGhostPenalty<Basis, 2> ghost(
            trace, penalty, scaling, normalized);
        iguana::Assembler<Basis, 2> assembler(space, patch, true);
        assembler.assemble_tangent(ghost, quadrature, zero);

        return Eigen::MatrixXd(stiffness_of(assembler));
    };

    const Eigen::MatrixXd base = stiffness(.3, 0, false);
    const double h_squared = .2 * width * .2 * height;

    REQUIRE((stiffness(.3, 2, false) - h_squared * base).norm()
            < 1e-12 * base.norm());
    REQUIRE((stiffness(-.3, 0, false) + base).norm() == 0.);

    // Quadratic across every face, (2!)^2 (2 · 2 + 1) = 20
    REQUIRE((stiffness(.3, 0, true) - base / 20.).norm()
            < 1e-12 * base.norm());
}

TEST_CASE("The generalized shifted boundary method holds a divergence-free "
          "quadratic flow exactly", "[assembler]")
{
    using Element = iguana::StokesStabilizedElement<Basis, 2>;

    const Basis basis = five_by_five();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const iguana::Boundary<double, 2> boundary = inner_quadrilateral();
    const int count = basis.grid().num_elements();

    // The volume fractions weigh the cells, of a space that keeps every
    // function and a quadrature over every cell
    const Eigen::VectorXd fractions =
        iguana::volume_fractions(patch, boundary);
    const CellClassification<double, 2> classification(
        iguana::cell_types(fractions));
    const iguana::FunctionSpace<Basis> space(
        basis,
        CellClassification<double, 2>(std::vector<CellType>(
            static_cast<std::size_t>(count), CellType::inside)),
        3);

    iguana::QuadratureDomain<double, 2> cells;

    for (const CellType type :
         {CellType::inside, CellType::cut, CellType::outside})
        cells.fill(basis.grid(), classification, type,
                   iguana::GaussLegendre<double, 2>(3));

    const iguana::QuadratureSkeleton<double, 2> faces(
        basis.grid(), iguana::jump_faces(basis.grid(), classification),
        iguana::GaussLegendre<double, 1>(3));
    const iguana::BoundaryProjection<double> projection =
        iguana::project_closest_points(patch, boundary, faces.points());
    const iguana::QuadratureSkeleton<double, 2> ghost_faces(
        basis.grid(), iguana::ghost_faces(basis.grid(), classification),
        iguana::GaussLegendre<double, 1>(3));

    const double viscosity = 1.5;
    const Element element(viscosity, 3.);
    const std::array<Element::U, 2> traces{Element::U(0), Element::U(1)};
    const std::array<Element::T, 2> fluxes{Element::T(viscosity, 0),
                                           Element::T(viscosity, 1)};
    const Element::P pressure;

    // f = −div(2μ ε(u)) + ∇p = (1 − 2μ, 1) for the quadratic flow
    Eigen::MatrixXd source(cells.num_points(), 2);
    source.col(0).setConstant(1. - 2. * viscosity);
    source.col(1).setConstant(1.);

    // The velocity at the closest points, which a projection gives in
    // parameter space, where the map scales each axis by its side
    const Eigen::MatrixXd closest = faces.points() + projection.distances;
    const Eigen::VectorXd x = width * closest.col(0);
    const Eigen::VectorXd y = height * closest.col(1);
    const std::array<Eigen::VectorXd, 2> data{x.cwiseProduct(x),
                                              -2. * x.cwiseProduct(y)};

    // Negative, as the pressure block of the symmetric form is
    const iguana::SkeletonGhostPenalty<Basis, 2> pressure_ghost(
        pressure, -.1 / viscosity, 2);

    iguana::Assembler<Basis, 2> assembler(space, patch, true);

    const auto assemble = [&](Vec coefficients) {
        assembler.assemble_tangent(element, cells, source, fractions,
                                   coefficients);
        assembler.assemble_residual(element, cells, source, fractions,
                                    coefficients);

        for (std::size_t component = 0; component < 2; ++component) {
            const iguana::SkeletonNitscheCondition<Basis, 2> face(
                traces[component], fluxes[component], 40. * viscosity);
            const iguana::SkeletonGhostPenalty<Basis, 2> ghost(
                traces[component], .1 * viscosity);

            assembler.assemble_tangent(face, faces, projection, 2,
                                       data[component], fractions,
                                       coefficients);
            assembler.assemble_residual(face, faces, projection, 2,
                                        data[component], fractions,
                                        coefficients);
            assembler.assemble_tangent(ghost, ghost_faces, coefficients);
            assembler.assemble_residual(ghost, ghost_faces, coefficients);
        }

        assembler.assemble_tangent(pressure_ghost, ghost_faces, coefficients);
        assembler.assemble_residual(pressure_ghost, ghost_faces, coefficients);
    };

    const Eigen::VectorXd exact = quadratic_flow(patch);
    assemble(Coefficients(exact));

    // Cell by cell, the weighted volume terms leave the jumps of the
    // weights times the traction on the faces, which the conditions
    // cancel, the expansions of order two reach the data exactly, and the
    // flow, one polynomial, does not jump
    REQUIRE(residual_of(assembler).cwiseAbs().maxCoeff()
            < 1e-11 * (stiffness_of(assembler) * exact).cwiseAbs().maxCoeff());

    // The two cells of each face gathered in the rows of its terms, their
    // shared functions once
    REQUIRE(tangent_defect(assembler, space.num_dofs(), assemble) < 1e-12);
}

TEST_CASE("Skeleton conditions need coupled faces, one weight per cell and a "
          "projection of their points", "[assembler]")
{
    const Basis basis = five_by_five();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const iguana::Boundary<double, 2> boundary = inner_quadrilateral();
    const int count = basis.grid().num_elements();

    const Eigen::VectorXd fractions =
        iguana::volume_fractions(patch, boundary);
    const std::vector<CellType> every(static_cast<std::size_t>(count),
                                      CellType::inside);
    const iguana::FunctionSpace<Basis> space(
        basis, CellClassification<double, 2>(every));

    const iguana::QuadratureSkeleton<double, 2> faces(
        basis.grid(),
        iguana::jump_faces(
            basis.grid(),
            CellClassification<double, 2>(iguana::cell_types(fractions))),
        iguana::GaussLegendre<double, 1>(3));
    const iguana::BoundaryProjection<double> projection =
        iguana::project_closest_points(patch, boundary, faces.points());

    const iguana::PoissonElement<Basis, 2>::U trace;
    const iguana::PoissonElement<Basis, 2>::Q flux;
    const iguana::SkeletonNitscheCondition<Basis, 2> face(trace, flux, 40.);
    const Eigen::VectorXd data = Eigen::VectorXd::Zero(faces.num_points());
    const Coefficients zero(Eigen::VectorXd::Zero(space.num_dofs()));

    // The symmetric method needs a penalty, the skew-symmetric one none,
    // but neither takes a negative one
    REQUIRE_THROWS_AS(
        (iguana::SkeletonNitscheCondition<Basis, 2>(trace, flux, 0.)),
        std::invalid_argument);
    REQUIRE_NOTHROW(
        (iguana::SkeletonNitscheCondition<Basis, 2>(trace, flux, 0., false)));
    REQUIRE_THROWS_AS(
        (iguana::SkeletonNitscheCondition<Basis, 2>(trace, flux, -1., false)),
        std::invalid_argument);

    // Faces left out of the pattern
    iguana::Assembler<Basis, 2> uncoupled(space, patch);

    REQUIRE_THROWS_AS(uncoupled.assemble_tangent(face, faces, data, fractions,
                                                 zero),
                      std::invalid_argument);

    // One weight short of the cells, and one value short of the points
    iguana::Assembler<Basis, 2> assembler(space, patch, true);
    const Eigen::VectorXd short_weights = fractions.head(count - 1);

    REQUIRE_THROWS_AS(assembler.assemble_tangent(face, faces, data,
                                                 short_weights, zero),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assembler.assemble_residual(face, faces, data,
                                                  short_weights, zero),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assembler.assemble_residual(face, faces, data.head(1),
                                                  fractions, zero),
                      std::invalid_argument);

    // A negative order, and a projection of other points
    const iguana::BoundaryProjection<double> other =
        iguana::project_closest_points(patch, boundary,
                                       faces.points().topRows(1));

    REQUIRE_THROWS_AS(assembler.assemble_tangent(face, faces, projection, -1,
                                                 data, fractions, zero),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assembler.assemble_tangent(face, faces, other, 2, data,
                                                 fractions, zero),
                      std::invalid_argument);

    // Shift weights for the six multi-indices of order 2, given another
    // order or one row short of the points
    iguana::BoundaryProjection<double> weighted = projection;
    weighted.shift_weights = Eigen::MatrixXd::Zero(faces.num_points(), 6);

    REQUIRE_NOTHROW(assembler.assemble_tangent(face, faces, weighted, 2, data,
                                               fractions, zero));
    REQUIRE_THROWS_AS(assembler.assemble_tangent(face, faces, weighted, 3, data,
                                                 fractions, zero),
                      std::invalid_argument);

    weighted.shift_weights.conservativeResize(faces.num_points() - 1, 6);

    REQUIRE_THROWS_AS(assembler.assemble_tangent(face, faces, weighted, 2, data,
                                                 fractions, zero),
                      std::invalid_argument);

    // A NURBS patch has no Taylor series for a projection
    using Rational = iguana::TensorNURBS<double, 2>;
    const Rational rational(basis,
                            Eigen::VectorXd::Ones(basis.num_functions()));
    const iguana::Patch<Rational, 2> rational_patch(rational,
                                                    patch.coefficients());
    const iguana::FunctionSpace<Rational> rational_space(
        rational, CellClassification<double, 2>(every));
    const iguana::PoissonElement<Rational, 2>::U rational_trace;
    const iguana::PoissonElement<Rational, 2>::Q rational_flux;
    const iguana::SkeletonNitscheCondition<Rational, 2> rational_face(
        rational_trace, rational_flux, 40.);
    iguana::Assembler<Rational, 2> on_rational(rational_space, rational_patch,
                                               true);

    REQUIRE_THROWS_AS(on_rational.assemble_tangent(rational_face, faces,
                                                   projection, 2, data,
                                                   fractions, zero),
                      std::invalid_argument);
}

TEST_CASE("A term on one field of a mixed space is the term of that field "
          "alone, at its degrees of freedom", "[assembler]")
{
    // Three fields of their own degrees on the elements of the quadratic
    // patch, with 24, 25 and 20 degrees of freedom
    const iguana::Patch<Basis, 2> patch = rectangle(uneven());
    const std::array<iguana::FunctionSpace<Basis>, 3> spaces{
        iguana::FunctionSpace<Basis>(cubic_by_quadratic(),
                                     all_cells(CellType::inside)),
        iguana::FunctionSpace<Basis>(quadratic_by_cubic(),
                                     all_cells(CellType::inside)),
        iguana::FunctionSpace<Basis>(uneven(), all_cells(CellType::inside))};
    const iguana::MixedFunctionSpace<Basis> mixed(
        {spaces[0], spaces[1], spaces[2]});
    const std::array<int, 3> offsets{0, 24, 49};

    // A boundary crossing the knot lines, and every interior face
    const iguana::QuadratureBoundary<double, 2> boundary =
        boundary_quadrature(patch, quadrilateral());
    const iguana::QuadratureSkeleton<double, 2> skeleton(
        patch.basis().grid(),
        iguana::ghost_faces(patch.basis().grid(), all_cells(CellType::cut)),
        iguana::GaussLegendre<double, 1>(4));
    const Eigen::VectorXd data = width * boundary.points().col(0)
                                 - 2. * height * boundary.points().col(1);

    iguana::Assembler<Basis, 2> assembler(mixed, patch, true);
    const Coefficients zero(Eigen::VectorXd::Zero(mixed.num_dofs()));
    const iguana::PoissonElement<Basis, 2>::U trace;

    for (std::size_t field = 0; field < 3; ++field) {
        INFO("field " << field);
        const iguana::FunctionSpace<Basis>& space = spaces[field];
        const Eigen::MatrixXd place =
            placement(69, offsets[field], space.num_dofs());
        const FieldTrace field_trace(field);
        iguana::Assembler<Basis, 2> alone(space, patch, true);
        const Coefficients alone_zero(
            Eigen::VectorXd::Zero(space.num_dofs()));

        // A penalty and its data
        const iguana::PenaltyCondition<Basis, 2> penalty(field_trace, 10.);
        const iguana::PenaltyCondition<Basis, 2> alone_penalty(trace, 10.);
        assembler.clear();
        assembler.assemble_tangent(penalty, boundary, data, zero);
        assembler.assemble_residual(penalty, boundary, data, zero);
        alone.assemble_tangent(alone_penalty, boundary, data, alone_zero);
        alone.assemble_residual(alone_penalty, boundary, data, alone_zero);

        REQUIRE(near(stiffness_of(assembler).toDense(),
                     place * stiffness_of(alone).toDense()
                         * place.transpose()));
        REQUIRE(near(load_of(assembler), place * load_of(alone)));

        // A ghost penalty, to the degrees of the field across the faces
        const iguana::SkeletonGhostPenalty<Basis, 2> ghost(field_trace, .3);
        const iguana::SkeletonGhostPenalty<Basis, 2> alone_ghost(trace, .3);
        assembler.clear();
        alone.clear();
        assembler.assemble_tangent(ghost, skeleton, zero);
        alone.assemble_tangent(alone_ghost, skeleton, alone_zero);

        REQUIRE(near(stiffness_of(assembler).toDense(),
                     place * stiffness_of(alone).toDense()
                         * place.transpose()));
    }
}

TEST_CASE("Several fields share no block size, and a ghost penalty reads "
          "the knots of its own field", "[assembler]")
{
    const iguana::Patch<Basis, 2> patch = rectangle(uneven());

    // A field of two components followed by one of one, whose degrees of
    // freedom come in no blocks
    const iguana::FunctionSpace<Basis> vector(uneven(),
                                              all_cells(CellType::inside), 2);
    const iguana::FunctionSpace<Basis> scalar(uneven(),
                                              all_cells(CellType::inside));
    const iguana::Assembler<Basis, 2> blocks(
        iguana::MixedFunctionSpace<Basis>({vector, scalar}), patch);
    PetscInt block_size = 0;
    check(MatGetBlockSize(blocks.tangent(), &block_size));

    REQUIRE(block_size == 1);

    // A first field with a repeated knot and a second with simple ones
    const Basis repeated(TensorGrid<double, 2>(
        {KnotVector<double>(3, {0., 0., 0., 0., .2, .6, .6, 1., 1., 1., 1.}),
         KnotVector<double>(2, {0., 0., 0., .7, 1., 1., 1.})}));
    const iguana::FunctionSpace<Basis> repeated_space(
        repeated, all_cells(CellType::inside));
    iguana::Assembler<Basis, 2> assembler(
        iguana::MixedFunctionSpace<Basis>({repeated_space, scalar}), patch,
        true);
    const Coefficients zero(Eigen::VectorXd::Zero(repeated_space.num_dofs()
                                                  + scalar.num_dofs()));
    const iguana::QuadratureSkeleton<double, 2> skeleton(
        patch.basis().grid(),
        iguana::ghost_faces(patch.basis().grid(), all_cells(CellType::cut)),
        iguana::GaussLegendre<double, 1>(4));

    const FieldTrace first(0);
    const FieldTrace second(1);
    const FieldTrace missing(2);
    const iguana::SkeletonGhostPenalty<Basis, 2> on_first(first, 1.);
    const iguana::SkeletonGhostPenalty<Basis, 2> on_second(second, 1.);
    const iguana::SkeletonGhostPenalty<Basis, 2> on_missing(missing, 1.);

    REQUIRE_NOTHROW(assembler.assemble_tangent(on_second, skeleton, zero));
    REQUIRE_THROWS_AS(assembler.assemble_tangent(on_missing, skeleton, zero),
                      std::invalid_argument);

    // (xi - .6)_+^2 on the first field, cubic and C^1 across its double knot
    // xi = .6, by Marsden's identity: for the functions reaching past .6,
    // the sums of the products of pairs of t_{i+1} - .6, ..., t_{i+3} - .6
    // over three. The second field is left at zero
    const std::vector<double>& t = repeated.axis(0).knots().values();
    const int count = repeated.axis(0).num_functions();
    Eigen::VectorXd kink = Eigen::VectorXd::Zero(count);

    for (int function = 0; function < count; ++function) {
        if (t[function + 4] <= .6)
            continue;

        double sum = 0.;
        double squares = 0.;

        for (int k = 1; k <= 3; ++k) {
            const double shifted = t[function + k] - .6;
            sum += shifted;
            squares += shifted * shifted;
        }

        kink(function) = (sum * sum - squares) / 6.;
    }

    Eigen::VectorXd v = Eigen::VectorXd::Zero(repeated_space.num_dofs()
                                              + scalar.num_dofs());

    for (int function = 0; function < repeated.num_functions(); ++function)
        v(function) = kink(function % count);

    // Its second derivative alone jumps, by 2 / width^2 in physical space,
    // across the faces of xi = .6, between cells of width .4 on either side
    // and heights .7 and .3, which the third derivatives alone would miss
    const double jump = 2. / (width * width);
    double expected = 0.;

    for (const double span : {.7, .3}) {
        const double size = std::sqrt(width * .4 * height * span);
        expected += std::pow(size, 3) * jump * jump * height * span;
    }

    assembler.clear();
    assembler.assemble_tangent(on_first, skeleton, zero);

    REQUIRE_THAT(v.dot(stiffness_of(assembler) * v),
                 WithinRel(expected, 1e-12));
}

TEST_CASE("Lagrange multipliers impose a trace and equal the negative of "
          "its flux", "[assembler][multipliers]")
{
    const Basis basis = uneven();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const CellClassification<double, 2> classification =
        all_cells(CellType::inside);
    const iguana::FunctionSpace<Basis> space(basis, classification);
    const iguana::QuadratureDomain<double, 2> cells =
        inside_quadrature(basis, classification);

    const std::array<Eigen::RowVector2d, 4> corners = rectangle_corners();
    const iguana::QuadratureBoundary<double, 2> sides =
        boundary_quadrature(patch, corners);

    const iguana::PoissonElement<Basis, 2> element;
    const iguana::PoissonElement<Basis, 2>::U trace;
    const iguana::LagrangeMultiplierCondition<Basis, 2> condition(
        trace, side_bases(), sides);

    // u = x^2 + x y, from the blossoms of each direction, with the source
    // f = −Δu = −2
    const KnotVector<double>& along_x = basis.grid().knots(0);
    const KnotVector<double>& along_y = basis.grid().knots(1);
    const Eigen::VectorXd ones_y =
        Eigen::VectorXd::Ones(basis.axis(1).num_functions());
    const Eigen::VectorXd u =
        product(width * width * truncated_power(along_x, 0.), ones_y)
        + product(width * grevilles(along_x), height * grevilles(along_y));
    const Eigen::VectorXd source =
        Eigen::VectorXd::Constant(cells.num_points(), -2.);

    const auto gradient = [](const Eigen::RowVector2d& x) {
        return Eigen::RowVector2d(2. * x(0) + x(1), x(0));
    };

    // The values of u at the points, which the map places by scaling each
    // axis by its side, and λ = −∂u/∂n, linear along each side
    const Eigen::MatrixXd x =
        sides.points() * Eigen::Vector2d(width, height).asDiagonal();
    const Eigen::VectorXd data =
        x.col(0).cwiseProduct(x.col(0) + x.col(1));
    const Eigen::VectorXd multipliers = side_coefficients(
        corners, [&gradient](const Eigen::RowVector2d& point,
                             const Eigen::RowVector2d& normal) {
            return -gradient(point).dot(normal);
        });

    Eigen::VectorXd unknowns(space.num_dofs() + condition.num_multipliers());
    unknowns << u, multipliers;

    iguana::Assembler<Basis, 2> assembler(space, patch, false,
                                          {std::cref(condition)});
    const Coefficients exact(unknowns);
    assembler.assemble_residual(element, cells, source, exact);
    assembler.assemble_residual(condition, data, exact);

    // ( ∇u, ∇v )_Ω + ( λ, v )_Γ = ( f, v )_Ω and ( μ, u − g )_Γ = 0 in
    // every row
    REQUIRE(residual_of(assembler).cwiseAbs().maxCoeff() < 1e-12);

    // The normals of the sides are those in parameter space, as the map
    // scales each axis
    Eigen::VectorXd flux(sides.num_points());

    for (int point = 0; point < sides.num_points(); ++point)
        flux(point) = gradient(x.row(point)).dot(sides.normals().row(point));

    REQUIRE((condition.values(multipliers) + flux).cwiseAbs().maxCoeff()
            < 1e-12);

    // Assembled by a form, the coupling and its transpose in the tangent
    // where the residual places them
    const Eigen::VectorXd cell_weights = Eigen::VectorXd::Ones(6);
    iguana::Form<Basis, 2> form;
    form.add_domain_integral(element, cells, source, cell_weights);
    form.add_multiplier_integral(condition, data);

    const auto assemble = [&](Vec coefficients) {
        form.assemble_tangent(assembler, coefficients);
        form.assemble_residual(assembler, coefficients);
    };

    REQUIRE(tangent_defect(assembler, static_cast<int>(unknowns.size()),
                           assemble)
            < 1e-12);
}

TEST_CASE("Lagrange multipliers impose the normal component of a vector "
          "trace", "[assembler][multipliers]")
{
    const Basis basis = uneven();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const CellClassification<double, 2> classification =
        all_cells(CellType::inside);
    const iguana::FunctionSpace<Basis> space(basis, classification, 2);
    const iguana::QuadratureDomain<double, 2> cells =
        inside_quadrature(basis, classification);

    const std::array<Eigen::RowVector2d, 4> corners = rectangle_corners();
    const iguana::QuadratureBoundary<double, 2> sides =
        boundary_quadrature(patch, corners);

    constexpr double lame = 1.2;
    constexpr double shear_modulus = .7;
    const iguana::ElasticityElement<Basis, 2> solid(lame, shear_modulus);
    const iguana::ElasticityElement<Basis, 2>::U along_x(0);
    const iguana::ElasticityElement<Basis, 2>::U along_y(1);
    const iguana::LagrangeMultiplierCondition<Basis, 2> condition(
        {std::cref(along_x), std::cref(along_y)}, side_bases(), sides);

    // The stretch u = (a x, b y) has F = I + diag(a, b), the strain
    // E = (FᵀF − I) / 2 and S = 2μ E + λ tr(E) I, all diagonal, so that the
    // traction P n of P = F S is normal to each side, λ = −n · P n
    const Eigen::Vector2d stretch(.3, -.2);
    const Eigen::Vector2d strain =
        stretch + stretch.cwiseProduct(stretch) / 2.;
    const Eigen::Vector2d stress =
        (Eigen::Vector2d::Ones() + stretch)
            .cwiseProduct(2. * shear_modulus * strain
                          + Eigen::Vector2d::Constant(lame * strain.sum()));

    // The values of u · n at the points, the normals of the sides being
    // those in parameter space, as the map scales each axis
    const Eigen::MatrixXd x =
        sides.points() * Eigen::Vector2d(width, height).asDiagonal();
    const Eigen::VectorXd data = (x * stretch.asDiagonal())
                                     .cwiseProduct(sides.normals())
                                     .rowwise()
                                     .sum();
    const Eigen::VectorXd multipliers = side_coefficients(
        corners, [&stress](const Eigen::RowVector2d&,
                           const Eigen::RowVector2d& normal) {
            return -normal.cwiseAbs2().dot(stress.transpose());
        });

    Eigen::VectorXd unknowns(space.num_dofs() + condition.num_multipliers());
    unknowns << linear_vector_field(patch, stretch.asDiagonal()), multipliers;

    iguana::Assembler<Basis, 2> assembler(space, patch, false,
                                          {std::cref(condition)});
    const Coefficients exact(unknowns);
    assembler.assemble_residual(solid, cells,
                                Eigen::MatrixXd::Zero(cells.num_points(), 2),
                                exact);
    assembler.assemble_residual(condition, data, exact);

    // ( P, ∇v )_Ω + ( λ, v · n )_Γ = 0 and ( μ, u · n − g )_Γ = 0 in every
    // row
    REQUIRE(residual_of(assembler).cwiseAbs().maxCoeff() < 1e-12);
}

TEST_CASE("Lagrange multipliers need a basis over each face, n components "
          "for a normal and the assembler they were given to",
          "[assembler][multipliers]")
{
    const Basis basis = uneven();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const iguana::FunctionSpace<Basis> space(basis,
                                             all_cells(CellType::inside));
    const iguana::QuadratureBoundary<double, 2> sides =
        boundary_quadrature(patch, rectangle_corners());

    const iguana::PoissonElement<Basis, 2>::U trace;
    const iguana::LagrangeMultiplierCondition<Basis, 2> condition(
        trace, side_bases(), sides);

    using Condition = iguana::LagrangeMultiplierCondition<Basis, 2>;
    using Components =
        std::vector<std::reference_wrapper<const iguana::Trace<Basis, 2>>>;

    // A face without a basis, a basis short of its face, and a normal of
    // one component
    std::vector<iguana::BSpline<double>> bases = side_bases();
    bases.pop_back();

    REQUIRE_THROWS_AS(Condition(trace, bases, sides), std::invalid_argument);

    bases = side_bases();
    bases.back() = iguana::BSpline<double>(1, {0., 0., .5, .5});

    REQUIRE_THROWS_AS(Condition(trace, bases, sides), std::invalid_argument);
    REQUIRE_THROWS_AS(Condition(Components{std::cref(trace)}, side_bases(),
                                sides),
                      std::invalid_argument);

    // One coefficient short of the multipliers
    REQUIRE_THROWS_AS(condition.values(Eigen::VectorXd::Zero(11)),
                      std::invalid_argument);

    // An assembler without the condition, and one given it twice
    iguana::Assembler<Basis, 2> without(space, patch);

    REQUIRE_THROWS_AS(without.assemble_tangent(condition),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((iguana::Assembler<Basis, 2>(
                          space, patch, false,
                          {std::cref(condition), std::cref(condition)})),
                      std::invalid_argument);

    // The coefficients of the space alone, and one value short of the
    // points
    iguana::Assembler<Basis, 2> assembler(space, patch, false,
                                          {std::cref(condition)});
    const Eigen::VectorXd data = Eigen::VectorXd::Zero(sides.num_points());
    const Eigen::VectorXd short_data = data.head(data.size() - 1);
    const Coefficients of_space(Eigen::VectorXd::Zero(space.num_dofs()));
    const Coefficients of_system(
        Eigen::VectorXd::Zero(space.num_dofs() + 12));

    REQUIRE_THROWS_AS(assembler.assemble_residual(condition, data, of_space),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assembler.assemble_residual(condition, short_data,
                                                  of_system),
                      std::invalid_argument);
}

TEST_CASE("Skeleton multipliers impose a quadratic flow across the faces "
          "where the weights jump, and tie their level to the pressure on a "
          "loop", "[assembler][multipliers]")
{
    using Element = iguana::StokesStabilizedElement<Basis, 2>;

    const Basis basis = five_by_five();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const iguana::Boundary<double, 2> boundary = inner_quadrilateral();
    const int count = basis.grid().num_elements();

    // The volume fractions weigh the cells, of a space that keeps every
    // function and a quadrature over every cell
    const Eigen::VectorXd fractions =
        iguana::volume_fractions(patch, boundary);
    const CellClassification<double, 2> classification(
        iguana::cell_types(fractions));
    const iguana::FunctionSpace<Basis> space(
        basis,
        CellClassification<double, 2>(std::vector<CellType>(
            static_cast<std::size_t>(count), CellType::inside)),
        3);

    iguana::QuadratureDomain<double, 2> cells;

    for (const CellType type :
         {CellType::inside, CellType::cut, CellType::outside})
        cells.fill(basis.grid(), classification, type,
                   iguana::GaussLegendre<double, 2>(3));

    const iguana::QuadratureSkeleton<double, 2> faces(
        basis.grid(), iguana::jump_faces(basis.grid(), classification),
        iguana::GaussLegendre<double, 1>(3));
    const iguana::BoundaryProjection<double> projection =
        iguana::project_closest_points(patch, boundary, faces.points());
    const iguana::QuadratureSkeleton<double, 2> ghost_faces(
        basis.grid(), iguana::ghost_faces(basis.grid(), classification),
        iguana::GaussLegendre<double, 1>(3));

    const double viscosity = 1.5;
    const Element element(viscosity, 3.);
    const std::array<Element::U, 2> traces{Element::U(0), Element::U(1)};
    const std::array<Element::T, 2> viscous{
        Element::T(viscosity, 0, 0.), Element::T(viscosity, 1, 0.)};
    const Element::P pressure;

    // f = −div(2μ ε(u)) + ∇p = (1 − 2μ, 1) for the quadratic flow
    Eigen::MatrixXd source(cells.num_points(), 2);
    source.col(0).setConstant(1. - 2. * viscosity);
    source.col(1).setConstant(1.);

    // The velocity at the closest points
    const Eigen::VectorXd x = projection.positions.col(0);
    const Eigen::VectorXd y = projection.positions.col(1);
    Eigen::MatrixXd data(x.size(), 2);
    data << x.cwiseProduct(x), -2. * x.cwiseProduct(y);

    const iguana::SkeletonGhostPenalty<Basis, 2> pressure_ghost(
        pressure, -.1 / viscosity, 2);
    const std::array<iguana::SkeletonGhostPenalty<Basis, 2>, 2> ghosts{
        iguana::SkeletonGhostPenalty<Basis, 2>(traces[0], .1 * viscosity),
        iguana::SkeletonGhostPenalty<Basis, 2>(traces[1], .1 * viscosity)};

    const Eigen::VectorXd flow = quadratic_flow(patch);
    const Eigen::VectorXd multipliers = side_coefficients(
        inner_corners(), [](const Eigen::RowVector2d& point,
                            const Eigen::RowVector2d&) {
            return point.sum();
        });

    Eigen::VectorXd exact(flow.size() + multipliers.size());
    exact << flow, multipliers;

    // The four sides alone, then as one loop, and both stabilized, which
    // the exact flow leaves as they are, as λ is its pressure
    const std::vector<std::vector<int>> loop{{0, 1, 2, 3}};
    const std::vector<std::pair<std::vector<std::vector<int>>, double>>
        variants{{{}, 0.}, {loop, 0.}, {{}, .4}, {loop, .4}};

    for (const auto& [loops, stabilization] : variants) {
        // Linear multipliers of two elements on each side, which hold the
        // pressure p = x + y there
        const iguana::SkeletonMultiplierCondition<Basis, 2> condition(
            {std::cref(traces[0]), std::cref(traces[1])},
            {std::cref(viscous[0]), std::cref(viscous[1])}, pressure,
            side_bases(), faces, projection, 2, 40. * viscosity, true, {},
            loops, stabilization);

        iguana::Assembler<Basis, 2> assembler(space, patch, true, {},
                                              {std::cref(condition)});

        const auto assemble = [&](Vec coefficients) {
            assembler.assemble_tangent(element, cells, source, fractions,
                                       coefficients);
            assembler.assemble_residual(element, cells, source, fractions,
                                        coefficients);
            assembler.assemble_tangent(condition, fractions);
            assembler.assemble_residual(condition, data, fractions,
                                        coefficients);

            for (const auto& ghost : ghosts) {
                assembler.assemble_tangent(ghost, ghost_faces, coefficients);
                assembler.assemble_residual(ghost, ghost_faces, coefficients);
            }

            assembler.assemble_tangent(pressure_ghost, ghost_faces,
                                       coefficients);
            assembler.assemble_residual(pressure_ghost, ghost_faces,
                                        coefficients);
        };

        assemble(Coefficients(exact));

        // The weighted volume terms leave the jumps of the weights times the
        // traction on the faces, whose viscous part the condition cancels and
        // whose pressure the multipliers do, carried from the sides to the
        // faces, and the expansions of order two reach the data exactly
        const double scale =
            (stiffness_of(assembler) * exact).cwiseAbs().maxCoeff();

        REQUIRE(residual_of(assembler).cwiseAbs().maxCoeff() < 1e-11 * scale);

        // The two cells of each face gathered in the rows of its terms, and the
        // coupling and its constraint where the residual places them
        REQUIRE(tangent_defect(assembler, static_cast<int>(exact.size()),
                               assemble)
                < 1e-12);

        if (loops.empty() || stabilization > 0)
            continue;

        // On the loop, the last multiplier ties the level of λ to the pressure:
        // a constant added to both leaves every multiplier row zero, and one
        // added to λ alone moves the last row by it times Σ_F |j| |F|
        const Eigen::Index num_dofs = flow.size();
        const double constant = .7;
        Eigen::VectorXd both = exact;
        Eigen::VectorXd alone = exact;
        alone.tail(multipliers.size()).array() += constant;
        both.tail(multipliers.size()).array() += constant;

        for (Eigen::Index function = 0; function < num_dofs / 3; ++function)
            both(3 * function + 2) += constant;

        double measure = 0.;

        for (int face = 0; face < faces.num_faces(); ++face) {
            const int first = faces.offsets()(face);
            const int count = faces.offsets()(face + 1) - first;
            const double jump = fractions(faces.cells()(face, 0))
                                - fractions(faces.cells()(face, 1));
            const double side =
                faces.directions()(face) == 0 ? height : width;
            measure += std::abs(jump) * side
                       * faces.weights().segment(first, count).sum();
    }

    assembler.clear();
    assemble(Coefficients(both));
    const Eigen::VectorXd tied = residual_of(assembler).tail(12);

    assembler.clear();
    assemble(Coefficients(alone));
    const Eigen::VectorXd moved = residual_of(assembler).tail(12);

    REQUIRE(tied.cwiseAbs().maxCoeff() < 1e-12);
    REQUIRE(moved.head(11).cwiseAbs().maxCoeff() < 1e-12);
    REQUIRE_THAT(moved(11), WithinRel(constant * measure, 1e-12));
    }
}

TEST_CASE("Skeleton multipliers need a trace and a flux per component, a "
          "basis read at every multiplier and the assembler they were given "
          "to", "[assembler][multipliers]")
{
    using Element = iguana::StokesStabilizedElement<Basis, 2>;
    using Condition = iguana::SkeletonMultiplierCondition<Basis, 2>;

    const Basis basis = five_by_five();
    const iguana::Patch<Basis, 2> patch = rectangle(basis);
    const iguana::Boundary<double, 2> boundary = inner_quadrilateral();
    const Eigen::VectorXd fractions =
        iguana::volume_fractions(patch, boundary);
    const CellClassification<double, 2> classification(
        iguana::cell_types(fractions));
    const iguana::FunctionSpace<Basis> space(
        basis,
        CellClassification<double, 2>(std::vector<CellType>(
            static_cast<std::size_t>(basis.grid().num_elements()),
            CellType::inside)),
        3);
    const iguana::QuadratureSkeleton<double, 2> faces(
        basis.grid(), iguana::jump_faces(basis.grid(), classification),
        iguana::GaussLegendre<double, 1>(3));
    const iguana::BoundaryProjection<double> projection =
        iguana::project_closest_points(patch, boundary, faces.points());

    const Element::U along_x(0);
    const Element::U along_y(1);
    const Element::T viscous_x(1., 0, 0.);
    const Element::T viscous_y(1., 1, 0.);
    const Element::P pressure;
    const Condition::Traces velocity{std::cref(along_x), std::cref(along_y)};
    const Condition::Fluxes fluxes{std::cref(viscous_x), std::cref(viscous_y)};

    // A trace short of the components, a negative order, no penalty for the
    // symmetric method, a negative one for the skew-symmetric method, and a
    // negative stabilization
    REQUIRE_THROWS_AS(Condition({std::cref(along_x)}, fluxes, pressure,
                                side_bases(), faces, projection, 2, 1.),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(Condition(velocity, fluxes, pressure, side_bases(),
                                faces, projection, -1, 1.),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(Condition(velocity, fluxes, pressure, side_bases(),
                                faces, projection, 2, 0.),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(Condition(velocity, fluxes, pressure, side_bases(),
                                faces, projection, 2, -1., false),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(Condition(velocity, fluxes, pressure, side_bases(),
                                faces, projection, 2, 1., true, {}, {}, -1.),
                      std::invalid_argument);

    // A side without a basis, a basis short of its side, and multipliers so
    // fine that some no closest point reads
    std::vector<iguana::BSpline<double>> bases = side_bases();
    bases.pop_back();

    REQUIRE_THROWS_AS(Condition(velocity, fluxes, pressure, bases, faces,
                                projection, 2, 1.),
                      std::invalid_argument);

    bases = side_bases();
    bases.back() = iguana::BSpline<double>(1, {0., 0., .5, .5});

    REQUIRE_THROWS_AS(Condition(velocity, fluxes, pressure, bases, faces,
                                projection, 2, 1.),
                      std::invalid_argument);

    std::vector<double> fine(1001);
    std::ranges::generate(fine, [k = 0]() mutable { return k++ / 1000.; });
    bases.assign(4, iguana::BSpline<double>(0, fine));

    REQUIRE_THROWS_AS(Condition(velocity, fluxes, pressure, bases, faces,
                                projection, 2, 1.),
                      std::invalid_argument);

    // One coefficient short of the multipliers
    const Condition condition(velocity, fluxes, pressure, side_bases(), faces,
                              projection, 2, 1.);

    REQUIRE_THROWS_AS(condition.values(Eigen::VectorXd::Zero(11)),
                      std::invalid_argument);

    // An assembler without the condition, one given it twice, and one
    // without the faces coupled
    iguana::Assembler<Basis, 2> without(space, patch, true);

    REQUIRE_THROWS_AS(without.assemble_tangent(condition, fractions),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((iguana::Assembler<Basis, 2>(
                          space, patch, true, {},
                          {std::cref(condition), std::cref(condition)})),
                      std::invalid_argument);

    iguana::Assembler<Basis, 2> uncoupled(space, patch, false, {},
                                          {std::cref(condition)});

    REQUIRE_THROWS_AS(uncoupled.assemble_tangent(condition, fractions),
                      std::invalid_argument);

    // A projection of other points, here the points twice, cell weights
    // short of the cells, data short of the points, and the coefficients of
    // the space alone
    Eigen::MatrixXd twice(2 * faces.num_points(), 2);
    twice << faces.points(), faces.points();
    const iguana::BoundaryProjection<double> other =
        iguana::project_closest_points(patch, boundary, twice);
    const Condition mismatched(velocity, fluxes, pressure, side_bases(),
                               faces, other, 2, 1.);

    iguana::Assembler<Basis, 2> assembler(
        space, patch, true, {}, {std::cref(condition), std::cref(mismatched)});
    const Eigen::VectorXd short_weights =
        fractions.head(fractions.size() - 1);
    const Eigen::MatrixXd data = Eigen::MatrixXd::Zero(faces.num_points(), 2);
    const Eigen::MatrixXd short_data = data.topRows(data.rows() - 1);
    const Coefficients of_space(Eigen::VectorXd::Zero(space.num_dofs()));
    const Coefficients of_system(
        Eigen::VectorXd::Zero(space.num_dofs() + 24));

    REQUIRE_THROWS_AS(assembler.assemble_tangent(mismatched, fractions),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assembler.assemble_tangent(condition, short_weights),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assembler.assemble_residual(condition, short_data,
                                                  fractions, of_system),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assembler.assemble_residual(condition, data, fractions,
                                                  of_space),
                      std::invalid_argument);
}
