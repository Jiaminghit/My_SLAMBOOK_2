#include <iostream>
#include <sophus/se3.hpp>
#include <Eigen/Core>
#include <g2o/core/base_vertex.h>
#include <g2o/core/base_binary_edge.h>
#include <g2o/core/block_solver.h>
#include <g2o/core/optimization_algorithm_levenberg.h>
#include <g2o/solvers/csparse/linear_solver_csparse.h>
#include <g2o/core/robust_kernel_impl.h>

#include "common.h"
#include "SnavelyReprojectionError.h"

using namespace std;
using namespace Sophus;
using namespace Eigen;

void SolveBA(BALProblem &bal_problem);

// 姿态和内参的结构
struct PoseAndIntrinsics
{
    // 构造函数 
    PoseAndIntrinsics() {}

    // 成员函数 - 从内存中构造 R t f
    explicit PoseAndIntrinsics(double *data_addr) {
        rotation = SO3d::exp(Vector3d(data_addr[0], data_addr[1], data_addr[2]));
        translation = Vector3d(data_addr[3], data_addr[4],data_addr[5]);
        focal = data_addr[6];
        k1 = data_addr[7];
        k2 = data_addr[8];
    }

    // 成员函数 - 将 R t f 写入内存
    void set_to(double *data_addr) {
        auto r = rotation.log();
        for (int i = 0; i < 3; ++i) {
            data_addr[i] = r[i];
            data_addr[i + 3] = translation[i];
        }
        data_addr[6] = focal;
        data_addr[7] = k1;
        data_addr[8] = k2;
    }

    SO3d rotation;
    Vector3d translation = Vector3d::Zero();
    double focal = 0;
    double k1 = 0, k2 = 0;  
};

// 构造图优化中的 顶点 Vertex 
// Pose 位姿顶点
class VertexPoseAndIntrinsics : public g2o::BaseVertex<9, PoseAndIntrinsics> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    // 构造函数
    VertexPoseAndIntrinsics() {}
    // 成员函数 - 重置
    virtual void setToOriginImpl() override {
        _estimate = PoseAndIntrinsics();
    }
    // 成员函数 - 更新
    virtual void oplusImpl(const double *update) override {
        _estimate.rotation = SO3d::exp(Vector3d(update[0], update[1], update[2])) * _estimate.rotation;
        _estimate.translation = Vector3d(update[3], update[4], update[5]) + _estimate.translation;
        _estimate.focal += update[6];
        _estimate.k1 += update[7];
        _estimate.k2 += update[8];
    }
    // 成员函数 - 投影
    Vector2d project(const Vector3d &point) {
        // P = Rp + t     
        Vector3d pc = _estimate.rotation * point + _estimate.translation;
        // (- pc_x / pc_z, -pc_y / pc_z, 1)
        pc = -pc / pc[2];
        // distortion 
        double r2 = pc.squaredNorm();
        double distortion = 1.0 + r2 * (_estimate.k1 + _estimate.k2 * r2);
        return Vector2d(_estimate.focal * distortion * pc[0], _estimate.focal * distortion * pc[1]);
    }
    virtual bool read(istream &in) { return true; }
    virtual bool write(ostream &out) const { return true; }
};
// Point 路标顶点
class VertexPoint : public g2o::BaseVertex<3, Vector3d> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    // 构造函数
    VertexPoint() {}
    // 成员函数 - 重置
    virtual void setToOriginImpl() override {
        _estimate = Vector3d(0, 0, 0);
    }
    // 成员函数 - 更新
    virtual void oplusImpl(const double *update) override {
        _estimate += Vector3d(update[0], update[1], update[2]);
    }

    virtual bool read(istream &in) { return true; }
    virtual bool write(ostream &out) const { return true; }
};

// 构造图优化中的 边 Edge
// 约束限制为 重投影 最小二乘法 
class EdgeProjection : public g2o::BaseBinaryEdge<2, Vector2d, VertexPoseAndIntrinsics, VertexPoint> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
    // 成员函数 - 计算重投影误差
    virtual void computeError() override {
        auto v0 = (VertexPoseAndIntrinsics *) _vertices[0];
        auto v1 = (VertexPoint *) _vertices[1];
        auto proj = v0->project(v1->estimate());
        _error = proj - _measurement;
    }

    virtual bool read(istream &in) { return true; }
    virtual bool write(ostream &out) const { return true; }
};

int main(int argc, char **argv) {
    
    if (argc != 2) {
        cout << "usage: bundle_adjustment_g2o bal_data.txt" << endl;
        return 1;
    }

    BALProblem bal_problem(argv[1]);
    bal_problem.Normalize();
    bal_problem.Perturb(0.1, 0.5, 0.5);
    bal_problem.WriteToPLYFile("initial.ply");
    SolveBA(bal_problem);
    bal_problem.WriteToPLYFile("final.ply");
    return 0;
}

void SolveBA(BALProblem &bal_problem) {
    // 初始化
    const int point_block_size = bal_problem.point_block_size();
    const int camera_block_size = bal_problem.camera_block_size();
    double *points = bal_problem.mutable_points();
    double *cameras = bal_problem.mutable_cameras();

    // 配置求解器
    // 定义物理特性
    typedef g2o::BlockSolver<g2o::BlockSolverTraits<9, 3>> BlockSolverType;
    // 定义线性求解器
    typedef g2o::LinearSolverCSparse<BlockSolverType::PoseMatrixType> LinearSolverType;
    // 组装 LM 优化算法
    auto solver = new g2o::OptimizationAlgorithmLevenberg(
        g2o::make_unique<BlockSolverType>(g2o::make_unique<LinearSolverType>()));
    // 创建优化器
    g2o::SparseOptimizer optimizer;
    optimizer.setAlgorithm(solver);
    optimizer.setVerbose(true);

    // 构建g2o问题
    // 添加观察点
    const double *observations = bal_problem.observations();
    // 添加相机顶点
    vector<VertexPoseAndIntrinsics *> vertex_pose_intrinsics;
    for (int i = 0; i < bal_problem.num_cameras(); ++i) {
        VertexPoseAndIntrinsics *v = new VertexPoseAndIntrinsics();
        double *camera = cameras + i * camera_block_size;
        v->setId(i);
        v->setEstimate(PoseAndIntrinsics(camera));
        optimizer.addVertex(v);
        vertex_pose_intrinsics.push_back(v);
    }
    // 添加路标顶点
    vector<VertexPoint *> vertex_points;
    for (int i = 0; i < bal_problem.num_points(); ++i) {
        VertexPoint *v = new VertexPoint();
        double *point = points + i * point_block_size;
        v->setId(i + bal_problem.num_cameras());
        v->setEstimate(Vector3d(point[0], point[1], point[2]));
        // 开启 Schur 补
        v->setMarginalized(true);

        optimizer.addVertex(v);
        vertex_points.push_back(v);
    }
    // 添加 边
    for (int i = 0; i < bal_problem.num_observations(); ++i) {
        EdgeProjection *edge = new EdgeProjection;
        edge->setVertex(0, vertex_pose_intrinsics[bal_problem.camera_index()[i]]);
        edge->setVertex(1, vertex_points[bal_problem.point_index()[i]]);
        edge->setMeasurement(Vector2d(observations[2 * i], observations[2 * i + 1]));
        edge->setInformation(Matrix2d::Identity());
        edge->setRobustKernel(new g2o::RobustKernelHuber);
        optimizer.addEdge(edge);
    } 

    // 执行优化
    optimizer.initializeOptimization();
    optimizer.optimize(40);
    // 将优化结果放回 bal_problem
    for (int i = 0; i < bal_problem.num_cameras(); ++i) {
        double *camera = cameras + i * camera_block_size;
        auto vertex = vertex_pose_intrinsics[i];
        auto estimate = vertex->estimate();
        estimate.set_to(camera);
    }
    for (int i = 0; i < bal_problem.num_points(); ++i) {
        double *point = points + i * point_block_size;
        auto vertex = vertex_points[i];
        for (int k = 0; k < 3; ++k) point[k] = vertex->estimate()[k];
    }
}