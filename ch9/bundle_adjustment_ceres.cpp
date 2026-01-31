#include <iostream>
#include <ceres/ceres.h>
#include "common.h"
#include "SnavelyReprojectionError.h"

using namespace std;

void SolveBA(BALProblem &bal_problem);

int main(int argc, char **argv) {
    // 检查
    if (argc != 2) {
        cerr << "usage: bundle_adjustment_ceres bal_data.txt" << endl;
        return 1;
    }
    BALProblem bal_problem(argv[1]);
    bal_problem.Normalize();
    bal_problem.Perturb(0.1, 0.5, 0.5);
    bal_problem.WriteToPLYFile("initial.ply");
    SolveBA(bal_problem);
    bal_problem.WriteToPLYFile("last.ply");

    return 0;
}

void SolveBA(BALProblem &bal_problem) {
    // 初始化
    // 点云参数尺寸 - 相机参数尺寸
    const int point_block_size = bal_problem.point_block_size();
    const int camera_block_size = bal_problem.camera_block_size();
    // 点云起始地址 - 相机起始地址
    double *points =bal_problem.mutable_points();
    double *cameras = bal_problem.mutable_cameras();
    // 观测结果地址
    const double *observations = bal_problem.observations();
    // 实例化一个ceres-Problem类
    ceres::Problem problem;

    for (int i = 0; i < bal_problem.num_observations(); ++i) {
        // 添加目标函数
        ceres::CostFunction *cost_function;
        cost_function = SnavelyReprojectionError::Create(observations[2 * i], observations[2 * i + 1]);

        // 增加鲁棒核函数
        ceres::LossFunction *loss_function = new ceres::HuberLoss(1.0);

        // 相机寻址 点云寻址
        double *camera = cameras + camera_block_size * bal_problem.camera_index()[i];
        double *point = points + point_block_size * bal_problem.point_index()[i];

        // ceres挂载
        problem.AddResidualBlock(cost_function, loss_function, camera, point);
    }
    cout << "Solving ceres BA .." << endl;
    // 配置求解器
    ceres::Solver::Options options;
    // 使用稀疏舒尔补方式求解增量方程
    options.linear_solver_type = ceres::LinearSolverType::SPARSE_SCHUR;
    options.minimizer_progress_to_stdout = true;
    ceres::Solver::Summary summary;
    // 求解
    ceres::Solve(options, &problem, &summary);
    cout << summary.FullReport() << "\n";
}