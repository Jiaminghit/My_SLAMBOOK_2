#include <iostream>
#include <fstream>
#include <string>

#include <g2o/types/slam3d/types_slam3d.h>
#include <g2o/core/block_solver.h>
#include <g2o/core/optimization_algorithm_levenberg.h>
#include <g2o/solvers/eigen/linear_solver_eigen.h>

using namespace std;

int main(int argc, char **argv) {
    
    // 输入检查
    if (argc != 2) {
        cerr << "Usage: pose_graph_g2o_SE3 sphere.g2o" << endl;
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
    typedef g2o::LinearSolverEigen<BlockSolverType::PoseMatrixType> LinearSolverType;
    auto solver = new g2o::OptimizationAlgorithmLevenberg(
        g2o::make_unique<BlockSolverType>(g2o::make_unique<LinearSolverType>()));
    g2o::SparseOptimizer optimizer;
    optimizer.setAlgorithm(solver);
    optimizer.setVerbose(true);
    
    // 读取并加入 Vertex 连接 Edge
    int vertexCnt = 0, edgeCnt = 0;
    while (!fin.eof()) {
        string name;
        fin >> name;
        if (name == "VERTEX_SE3:QUAT") {
            g2o::VertexSE3 *v = new g2o::VertexSE3();
            int index = 0;
            fin >> index;
            v->setId(index);
            v->read(fin);
            optimizer.addVertex(v);
            vertexCnt++;
            if (index == 0) v->setFixed(true);
        } else if (name == "EDGE_SE3:QUAT") {
            g2o::EdgeSE3 *e = new g2o::EdgeSE3();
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
    optimizer.save("results.g2o");

    return 0;
}