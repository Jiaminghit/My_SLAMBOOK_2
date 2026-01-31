#include <iostream>
#include <opencv2/core/core.hpp>
#include <opencv2/features2d/features2d.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/calib3d/calib3d.hpp>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/SVD>

#include <chrono>

#include <g2o/core/base_vertex.h>
#include <g2o/core/base_unary_edge.h>
#include <g2o/core/sparse_optimizer.h>
#include <g2o/core/block_solver.h>
#include <g2o/core/solver.h>
#include <g2o/core/optimization_algorithm_gauss_newton.h>
#include <g2o/solvers/dense/linear_solver_dense.h>

#include <sophus/se3.hpp>

using namespace std;
using namespace cv;

void find_feature_matches(const Mat &img_1, const Mat &img_2, 
                          vector<KeyPoint> &keypoints_1, vector<KeyPoint> &keypoints_2,
                          vector<DMatch> &matches);

Point2d pixel2camera(const Point2d &p, const Mat K);

void pose_estimation_3d3d(const vector<Point3f> &pts1, const vector<Point3f>&pts2, Mat &R, Mat &t);

void bundleAdjustment(const vector<Point3f> &pts1, const vector<Point3f> &pts2, Mat &R, Mat &t);

Mat K = (Mat_<double>(3, 3) << 520.9, 0, 325.1, 0, 521.0, 249.7, 0, 0, 1);

int main(int argc, char **argv) {
    // 检测输入
    if (argc != 5) {
        cerr << "usage : pose_estimate_2d2d image1 image2 depth1 depth2" << endl;
        return 1;
    }
    // 读取图像
    Mat img1 = imread(argv[1], IMREAD_COLOR);
    Mat img2 = imread(argv[2], IMREAD_COLOR);
    assert(img1.data && img2.data && "Can not load images!");

    // 特征提取与匹配部分
    vector<KeyPoint> keypoints_1, keypoints_2;
    vector<DMatch> matches;
    find_feature_matches(img1, img2, keypoints_1, keypoints_2, matches);
    cout << "共找到：" << matches.size() << "组匹配点" << endl;

    // 建立3D点
    Mat d1 = imread(argv[3], IMREAD_UNCHANGED);
    Mat d2 = imread(argv[4], IMREAD_UNCHANGED);
    vector<Point3f> pts_3d_1, pts_3d_2;
    for (DMatch m : matches) {
        ushort d_1 = d1.ptr<unsigned short>(int(keypoints_1[m.queryIdx].pt.y))[int(keypoints_1[m.queryIdx].pt.x)];
        ushort d_2 = d2.ptr<unsigned short>(int(keypoints_2[m.trainIdx].pt.y))[int(keypoints_2[m.trainIdx].pt.x)];
        if (d_1 == 0 || d_2 == 0) continue;
        float dd_1 = d_1 / 5000.0;
        float dd_2 = d_2 / 5000.0;
        Point2d pq_1 = pixel2camera(keypoints_1[m.queryIdx].pt, K);
        Point2d pq_2 = pixel2camera(keypoints_2[m.trainIdx].pt, K);
        // 三维点坐标
        pts_3d_1.push_back(Point3f(pq_1.x * dd_1, pq_1.y * dd_1, dd_1)); 
        pts_3d_2.push_back(Point3f(pq_2.x * dd_2, pq_2.y * dd_2, dd_2)); 
    }
    cout << "3d-3d pairs: " << pts_3d_1.size() << endl;

    Mat R, t;
    // 使用 SVD 方法求解 ICP
    pose_estimation_3d3d(pts_3d_1, pts_3d_2, R, t);
    cout << "ICP via SVD results: " << endl;
    cout << "R = " << R << endl;
    cout << "t = " << t << endl;
    cout << "R_inv = " << R.t() << endl;
    cout << "t_inv = " << -R.t() * t << endl;

    // 使用 g2o 方法求解 ICP
    bundleAdjustment(pts_3d_1, pts_3d_2, R, t);
    // 验证 p1 = R * p2 + t
    for (int i = 0; i < 5; i++) {
    cout << "p1 = " << pts_3d_1[i] << endl;
    cout << "p2 = " << pts_3d_2[i] << endl;
    cout << "(R*p2+t) = " <<
         R * (Mat_<double>(3, 1) << pts_3d_2[i].x, pts_3d_2[i].y, pts_3d_2[i].z) + t
         << endl;
    cout << endl;
  }
    return 0;
}

Point2d pixel2camera(const Point2d &p, const Mat K) {
    return Point2d((p.x - K.at<double>(0, 2)) / K.at<double>(0, 0),
                   (p.y - K.at<double>(1, 2)) / K.at<double>(1, 1));
}

void find_feature_matches(const Mat &img_1, const Mat &img_2, 
                          vector<KeyPoint> &keypoints_1, vector<KeyPoint> &keypoints_2,
                          vector<DMatch> &matches) {
    // 初始化
    Mat descriptors_1, descriptors_2;
    vector<DMatch> match;  // 预存匹配特征点
    Ptr<FeatureDetector> detector = ORB::create();
    Ptr<DescriptorExtractor> descriptor = ORB::create();
    Ptr<DescriptorMatcher> matcher = DescriptorMatcher::create("BruteForce-Hamming");

    // Oriented Fast特征检测
    detector->detect(img_1, keypoints_1);
    detector->detect(img_2, keypoints_2);

    // 生成BRIEF描述子
    descriptor->compute(img_1, keypoints_1, descriptors_1);
    descriptor->compute(img_2, keypoints_2, descriptors_2);

    // 特征匹配
    matcher->match(descriptors_1, descriptors_2, match);
    // 根据Hamming距离筛选匹配点
    double min_dist = 10000, max_dist = 0;
    for (int i = 0; i < descriptors_1.rows; i++) {
        double dist = match[i].distance;
        if(dist < min_dist) min_dist = dist;
        if(dist > max_dist) max_dist = dist;
    }
    printf("-- Max dist : %f \n", max_dist);
    printf("-- Min dist : %f \n", min_dist);

    for (int i = 0; i < descriptors_1.rows; i++) {
        if(match[i].distance < max(2 * min_dist, 30.0)) matches.push_back(match[i]);
    }
}

void pose_estimation_3d3d(const vector<Point3f> &pts1, const vector<Point3f>&pts2, Mat &R, Mat &t) {
    
    // 去质心坐标
    Point3f p1, p2;
    int N = pts1.size();
    for (int i = 0; i < N; i++) {
        p1 += pts1[i];
        p2 += pts2[i];
    }
    p1 = Point3f(Vec3f(p1) / N);
    p2 = Point3f(Vec3f(p2) / N);
    vector<Point3f> q1(N), q2(N);
    for (int i = 0; i < N; i++) {
        q1[i] = pts1[i] - p1;
        q2[i] = pts2[i] - p2;
    }

    // 计算 W = sum (q1 * q2 ^T)
    Eigen::Matrix3d W = Eigen::Matrix3d::Zero();
    for (int i = 0; i < N; i++) {
        W += Eigen::Vector3d(q1[i].x, q1[i].y, q1[i].z) 
            * Eigen::Vector3d(q2[i].x, q2[i].y, q2[i].z).transpose();
    }
    cout << "W = " << W << endl;

    // 对 W 进行SVD分解
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(W, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d U = svd.matrixU();
    Eigen::Matrix3d V = svd.matrixV();
    cout << "U = " << U << endl;
    cout << "V = " << V << endl;

    // 计算 R = U * V ^ T
    Eigen::Matrix3d R_eigen = U * V.transpose();
    if (R_eigen.determinant() < 0) R_eigen = -R_eigen;

    // 计算 t = p1 - R * p2
    Eigen::Vector3d t_eigen = Eigen::Vector3d(p1.x, p1.y, p1.z) - R_eigen * Eigen::Vector3d(p2.x, p2.y, p2.z);

    // 格式转化
    R  = (Mat_<double>(3, 3) << R_eigen(0, 0), R_eigen(0, 1), R_eigen(0, 2),
                                R_eigen(1, 0), R_eigen(1, 1), R_eigen(1, 2),
                                R_eigen(2, 0), R_eigen(2, 1), R_eigen(2, 2));
    t = (Mat_<double>(3, 1) << t_eigen(0, 0), t_eigen(1, 0), t_eigen(2, 0));
}

class VertexPose : public g2o::BaseVertex<6, Sophus::SE3d> {
    public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

    virtual void setToOriginImpl() override {
        _estimate = Sophus::SE3d();
    }

    virtual void oplusImpl(const double *update) override {
        Eigen::Matrix<double, 6, 1> update_eigen;
        update_eigen << update[0], update[1], update[2], update[3], update[4], update[5];
        _estimate = Sophus::SE3d::exp(update_eigen) * _estimate;
    }

    virtual bool read(istream &in) override { return true; }

    virtual bool write(ostream &out) const override { return true; }
};

class EdgeProjectXYZRGBDPoseOnly : public g2o::BaseUnaryEdge<3, Eigen::Vector3d, VertexPose> {
    public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;


    EdgeProjectXYZRGBDPoseOnly(const Eigen::Vector3d &point) : _point(point) {}


    virtual void computeError() override {
        const VertexPose *pose = static_cast<const VertexPose *> (_vertices[0]);
        _error = _measurement - pose->estimate() * _point;
    }

    virtual void linearizeOplus() override {
        VertexPose *pose = static_cast<VertexPose *> (_vertices[0]);
        Sophus::SE3d T = pose->estimate();
        Eigen::Vector3d xyz_trans = T * _point;
        _jacobianOplusXi.block<3, 3>(0, 0) = -Eigen::Matrix3d::Identity();
        _jacobianOplusXi.block<3, 3>(0, 3) = Sophus::SO3d::hat(xyz_trans);
     }
    
    virtual bool read(istream &in) override { return true; }

    virtual bool write(ostream &out) const override { return true; }

    protected:
    Eigen::Vector3d _point;
};

void bundleAdjustment(const vector<Point3f> &pts1, const vector<Point3f> &pts2, Mat &R, Mat &t) {
    // 设定g2o
    typedef g2o::BlockSolverX BlockSolverType;
    
    // 指定线性求解器类型
    typedef g2o::LinearSolverDense<BlockSolverType::PoseMatrixType> LinearSolverType;
    
    // 选择梯度下降方法构建求解器
    auto solver = new g2o::OptimizationAlgorithmGaussNewton(
        g2o::make_unique<BlockSolverType>(g2o::make_unique<LinearSolverType>()));
    g2o::SparseOptimizer optimizer;
    optimizer.setAlgorithm(solver);
    optimizer.setVerbose(true);
    
    // 设置端点
    VertexPose *pose = new VertexPose();
    pose->setId(0);
    pose->setEstimate(Sophus::SE3d());
    optimizer.addVertex(pose);

    // 设置边
    for (size_t i = 0; i < pts1.size(); i++) {
        EdgeProjectXYZRGBDPoseOnly *edge = new 
        EdgeProjectXYZRGBDPoseOnly(Eigen::Vector3d(pts2[i].x, pts2[i].y, pts2[i].z));
        edge->setVertex(0, pose);
        edge->setMeasurement(Eigen::Vector3d(pts1[i].x, pts1[i].y, pts1[i].z));
        edge->setInformation(Eigen::Matrix3d::Identity());
        optimizer.addEdge(edge);
    }
    
    // 进行非线性优化
    chrono::steady_clock::time_point t1 = chrono::steady_clock::now();
    optimizer.initializeOptimization();
    optimizer.optimize(10);
    chrono::steady_clock::time_point t2 = chrono::steady_clock::now();
    chrono::duration<double> time_used = chrono::duration_cast<chrono::duration<double>>(t2 - t1);
    cout << "optimization costs time: " << time_used.count() << " seconds." << endl;

    // 输出 传递参数
    cout << "T = \n" << pose->estimate().matrix() << endl;

    Eigen::Matrix3d R_eigen = pose->estimate().rotationMatrix();
    Eigen::Vector3d t_eigen = pose->estimate().translation();
    R = (Mat_<double>(3, 3) << R_eigen(0, 0), R_eigen(0, 1), R_eigen(0, 2),
                               R_eigen(1, 0), R_eigen(1, 1), R_eigen(1, 2),
                               R_eigen(2, 0), R_eigen(2, 1), R_eigen(2, 2));
    t = (Mat_<double>(3, 1) << t_eigen(0, 0), t_eigen(1, 0), t_eigen(2, 0));
}