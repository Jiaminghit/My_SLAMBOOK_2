#include <iostream>
#include <fstream>
#include <string>

#include <Eigen/Core>

#include <sophus/se3.hpp>

#include <g2o/core/base_vertex.h>
#include <g2o/core/base_binary_edge.h>
#include <g2o/core/block_solver.h>
#include <g2o/core/optimization_algorithm_levenberg.h>
#include <g2o/solvers/eigen/linear_solver_eigen.h>

using namespace std;
using namespace Eigen;
using Sophus::SE3d;
using Sophus::SO3d;

typedef Matrix<double, 6, 6> Matrix6d;
typedef Matrix<double, 6, 1> Vector6d;

// 定义JR的近似
Matrix6d JRInv(const SE3d &e) {
    Matrix6d J;
    J.block(0, 0, 3, 3) = SO3d::hat(e.so3().log());
    J.block(0, 3, 3, 3) = SO3d::hat(e.translation());
    J.block(3, 0, 3, 3) = Matrix3d::Zero(3, 3);
    J.block(3, 3, 3, 3) = SO3d::hat(e.so3().log());
    J = 0.5 * J + Matrix6d::Identity();
    return J;
}

// 定义 位姿图 李代数顶点
class VertexSE3LieAlgebra : public g2o::BaseVertex<6, SE3d> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

    virtual bool read(istream &is) override {
        double data[7];
        for (int i = 0; i < 7; i++) is >> data[i];
        setEstimate(SE3d(
                    Quaterniond(data[6], data[3], data[4],data[5]), //qw, qx, qy, qz
                    Vector3d(data[0], data[1], data[2]))); // tx, ty, tz
        return true;
    }

    // 写入格式 ： VERTEX_SE3:QUAT  ID  tx  ty  tz  qx  qy  qz  qw
    virtual bool write(ostream &os) const override {
        os << id() << " ";
        Quaterniond q = _estimate.unit_quaternion();
        os << _estimate.translation().transpose() << " ";
        os << q.coeffs()[0] << " " << q.coeffs()[1] << " " << q.coeffs()[2] << " " << q.coeffs()[3] << endl;
        return true;
    }

    virtual void setToOriginImpl() override {
        _estimate = SE3d();
    }

    // 左乘更新
    virtual void oplusImpl(const double *update) override {
        Vector6d up;
        up << update[0], update[1], update[2], update[3], update[4], update[5];
        _estimate = SE3d::exp(up) * _estimate;
    }
}; 

// 定义位姿图 两个位姿李代数的边
class EdgeSE3LieAlgebra : public g2o::BaseBinaryEdge<6, SE3d, VertexSE3LieAlgebra, VertexSE3LieAlgebra> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    // 读取 EDGE_SE3:QUAT  id1  id2  dx dy dz qx qy qz qw  I11 I12 ... I66
    virtual bool read(istream &is) override {
        double data[7];
        for (int i = 0; i < 7; i++) is >> data[i];
        Quaterniond q(data[6], data[3], data[4], data[5]); // qw, qx, qy, qz 
        q.normalize();
        setMeasurement(SE3d(q, Vector3d(data[0], data[1], data[2]))); // 构造观测位姿矩阵
        // 生成 6 * 6 信息矩阵
        for (int i = 0; i < information().rows() && is.good(); i++){
            for(int j = i; j < information().cols() && is.good(); j++) {
                is >> information()(i, j);
                if (i != j) information()(j, i) = information()(i, j); 
            }
        }
        return true;
    }

    // 写入格式 EDGE_SE3:QUAT  id1  id2  dx dy dz qx qy qz qw  I11 I12 ... I66
    virtual bool write(ostream &os) const override {
        auto *v1 = static_cast<VertexSE3LieAlgebra *> (_vertices[0]);
        auto *v2 = static_cast<VertexSE3LieAlgebra *> (_vertices[1]);
        os << v1->id() << " " << v2->id() << " ";
        SE3d m = _measurement;
        Eigen::Quaterniond q = m.unit_quaternion();
        os << m.translation().transpose() << " ";
        os << q.coeffs()[0] << " " << q.coeffs()[1] << " " << q.coeffs()[2] << " " << q.coeffs()[3] << " ";

        // 信息矩阵
        for (int i = 0; i < information().rows(); i++) {
            for (int j = i; j < information().cols(); j++) {
                os << information()(i, j) << " ";
            }
        }
        os << endl;
        return true;
    }

    // 误差 计算 
    // e = ln( inv(Tij) * inv(Ti) * Tj )
    virtual void computeError() override {
        SE3d v1 = (static_cast<VertexSE3LieAlgebra *> (_vertices[0]))->estimate();
        SE3d v2 = (static_cast<VertexSE3LieAlgebra *> (_vertices[1]))->estimate();
        _error = (_measurement.inverse() * v1.inverse() * v2).log();
    }
    
    // 雅可比矩阵 计算
    // Ji = - JRInv * Ad(inv(Tj))
    // Jj = JRInv * Ad(inv(Tj))
    virtual void linearizeOplus() override {
        SE3d v1 = (static_cast<VertexSE3LieAlgebra *> (_vertices[0]))->estimate();
        SE3d v2 = (static_cast<VertexSE3LieAlgebra *> (_vertices[1]))->estimate();
        Matrix6d J = JRInv(SE3d::exp(_error));
        _jacobianOplusXi = - J * v2.inverse().Adj();
        _jacobianOplusXj = J * v2.inverse().Adj();
    }
};

int main(int argc, char **argv) {
    // 输入检查
    if (argc != 2) {
        cerr << "Usage: pose_graph_g2o_lie_algebra sphere.g2o" << endl;
        return 1;
    }
    ifstream fin(argv[1]);
    if (!fin) {
        cout << "file :" << argv[1] << "doesn't exist!" << endl;
        return 1;
    }
    
    // 配置 g2o 求解器
    // 1. 定数学求解器 (LinearSolver)：用 Eigen 还是 CSparse？
    // 2. 定矩阵分块器 (BlockSolver)：<6,3> (BA) 还是 <6,6> (位姿图)？
    // 3. 定迭代策略 (Algorithm)：LM 还是 GN？
    // 4. 装进优化器 (Optimizer)
    typedef g2o::BlockSolver<g2o::BlockSolverTraits<6, 6>> BlockSolverType;
    typedef g2o::LinearSolverEigen<BlockSolverType::PoseMatrixType> LinearSolveType;
    auto solver = new g2o::OptimizationAlgorithmLevenberg(
        g2o::make_unique<BlockSolverType>(g2o::make_unique<LinearSolveType>()));
    g2o::SparseOptimizer optimizer;
    optimizer.setAlgorithm(solver);
    optimizer.setVerbose(true);

    // 读取并加入 Vertex 连接 Edge
    int vertexCnt = 0, edgeCnt = 0;
    while (!fin.eof()) {
        string name;
        fin >> name;
        if (name == "VERTEX_SE3:QUAT") {
            VertexSE3LieAlgebra *v = new VertexSE3LieAlgebra();
            int index = 0;
            fin >> index;
            v->setId(index);
            v->read(fin);
            optimizer.addVertex(v);
            vertexCnt++;
            if (index == 0) v->setFixed(true);
        } else if (name == "EDGE_SE3:QUAT") {
            EdgeSE3LieAlgebra *e = new EdgeSE3LieAlgebra();
            int idx1, idx2;
            fin >> idx1 >> idx2;
            e->setId(edgeCnt++);
            e->setVertex(0, optimizer.vertices()[idx1]);
            e->setVertex(1, optimizer.vertices()[idx2]);
            e->read(fin);
            optimizer.addEdge(e);
        }
        if (!fin.good()) break;
    }

    // 优化 与 存盘
    cout << "read total " << vertexCnt << "vertices, " << edgeCnt << "edges." << endl;
    cout << "optimizing ..." << endl;
    optimizer.initializeOptimization();
    optimizer.optimize(30);
    cout << "saving optimization results ..." << endl;
    optimizer.save("results_1.g2o");

    return 0;
}