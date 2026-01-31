#include <opencv2/opencv.hpp>
#include <Eigen/Core>
#include <Eigen/Dense>
#include <sophus/se3.hpp>
#include <boost/format.hpp>
using namespace std;

typedef vector<Eigen::Vector2d, Eigen::aligned_allocator<Eigen::Vector2d>> VecVector2d;
typedef Eigen::Matrix<double, 6, 6> Matrix6d;
typedef Eigen::Matrix<double, 2, 6> Matrix26d;
typedef Eigen::Matrix<double, 6, 1> Vector6d;

// 相机内参
double fx = 718.856, fy = 718.856, cx = 607.1928, cy = 185.2157;
double baseline = 0.573;

// 路径
string left_file = "./left.png";
string disparity_file = "./disparity.png";
boost::format fmt_others("./%06d.png");

// 用于并行计算 Jaccobi 矩阵的类
class JacobianAccumulator {
public:
    JacobianAccumulator (
        const cv::Mat &img1_, const cv::Mat &img2_,
        const VecVector2d &px_ref_, const vector<double> depth_ref_,
        Sophus::SE3d &T21_) : 
    img1(img1_), img2(img2_), px_ref(px_ref_), depth_ref(depth_ref_), T21(T21_) 
    { projection = VecVector2d(px_ref.size(), Eigen::Vector2d(0, 0)); }

    // 成员函数 —— 分区计算 Jaccobi 矩阵
    void accumulate_jacobian (const cv::Range &range);

    // 成员函数 —— 获取 黑塞H 矩阵
    Matrix6d hessian() const { return H; }

    // 成员函数 —— 获取 b 矩阵
    Vector6d bias() const { return b; }

    // 成员函数 —— 获取总的损失 cost
    double cost_func() const { return cost; }

    // 成员函数 —— 获取投影点 projection points 
    VecVector2d projected_points() const { return projection; }
    
    // 成员函数 —— reset H, b, cost
    void reset() {
        H = Matrix6d::Zero();
        b = Vector6d::Zero();
        cost = 0;
    }
private: 
    const cv::Mat &img1;
    const cv::Mat &img2;
    const VecVector2d &px_ref;
    const vector<double> depth_ref;
    Sophus::SE3d &T21;
    
    // 缓存
    VecVector2d projection;

    // 累加值
    Matrix6d H = Matrix6d::Zero();
    Vector6d b = Vector6d::Zero();
    double cost = 0;

    // 多线程锁
    mutex hessian_mutex;
    };

void DirectPoseEstimationSingleLayer (const cv::Mat &img1, const cv::Mat &img2,
                                      const VecVector2d &px_ref, const vector<double> depth_ref,
                                      Sophus::SE3d &T21);

void DirectPoseEstimationMultiLayer (const cv::Mat &img1, const cv::Mat &img2,
                                      const VecVector2d &px_ref, const vector<double> depth_ref,
                                      Sophus::SE3d &T21);

// 双线性插值计算某一位置像素值
inline float GetPixelValue( const cv::Mat &img, float x, float y) {
    // 边界检查
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if (x >= img.cols - 1) x = img.cols - 2;
    if (y >= img.rows - 1) y = img.rows - 2;

    float xx = x - floor(x);
    float yy = y - floor(y);
    int x_a1 = std::min(img.cols - 1, int(x + 1));
    int y_a1 = std::min(img.rows - 1, int(y + 1));
    // 双线性插值
    return (1 - xx) * (1 - yy) * img.at<uchar>(y, x) +
           (1 - xx) * yy * img.at<uchar>(y_a1, x) + 
           xx * (1 - yy) * img.at<uchar>(y, x_a1) +
           xx * yy * img.at<uchar>(y_a1, x_a1);
}

int main(int argc, char **argv) {
    
    cv::Mat left_img = cv::imread(left_file, 0);
    cv::Mat disparity_img = cv::imread(disparity_file, 0);

    cv::RNG rng;
    int nPoints = 2000;
    int boarder = 20;
    VecVector2d pixels_ref;
    vector<double> depth_ref;

    for (int i = 0; i < nPoints; i++) {
        int x = rng.uniform(boarder, left_img.cols - boarder);
        int y = rng.uniform(boarder, left_img.rows - boarder);
        double disparity = disparity_img.at<uchar>(y, x);
        double depth = fx * baseline / disparity;
        pixels_ref.push_back(Eigen::Vector2d(x, y));
        depth_ref.push_back(depth);
    }

    Sophus::SE3d T_cur_ref;
    // 使用 left 图像连续追踪
    for (int i = 1; i < 6; i++) {
        cv::Mat img = cv::imread((fmt_others % i).str(), 0);
        if (img.empty()) {
            cerr << "Error, Can't load image:" << (fmt_others % i).str() << endl;
        }
        // DirectPoseEstimationSingleLayer(left_img, img, pixels_ref, depth_ref, T_cur_ref);
        DirectPoseEstimationMultiLayer(left_img, img, pixels_ref, depth_ref, T_cur_ref);
    }

    return 0;
}

void JacobianAccumulator::accumulate_jacobian(const cv::Range &range) {
    // 初始化
    const int half_patch_size = 1;
    int cnt_good = 0;
    // 对批处理的 hessian, b, cost 记录
    Matrix6d hessian = Matrix6d::Zero();
    Vector6d bias = Vector6d::Zero();
    double cost_temp = 0;

    // 进行批进程处理
    for (size_t i = range.start; i < range.end; i++) {
        // 投影变换
        // X = (u - cx) * Z / fx
        // Y = (v - cy) * Z / fy
        // Z = 1 * Z
        Eigen::Vector3d point_ref = 
        depth_ref[i] * Eigen::Vector3d((px_ref[i][0] - cx) / fx, (px_ref[i][1] - cy) / fy, 1);
        Eigen::Vector3d point_cur = T21 * point_ref;
        if (point_cur[2] < 0) continue;
        // u = fx * X / Z + cx
        // v = fy * Y / Z + cy
        float u = fx * point_cur[0] / point_cur[2] + cx;
        float v = fy * point_cur[1] / point_cur[2] + cy;
        if (u < half_patch_size || u > img2.cols - half_patch_size || 
            v < half_patch_size || v > img2.rows - half_patch_size) continue;
        projection[i] = Eigen::Vector2d(u, v);
        // 定义 Jacobian 矩阵的中用到的参数
        double X = point_cur[0], Y = point_cur[1], Z = point_cur[2];
        double Z2 = Z * Z, Z_inv = 1 / Z, Z2_inv = 1 / Z2;
        cnt_good++;

        // 计算最小二乘 error 和 Jacobian 矩阵
        for (int x = -half_patch_size; x <= half_patch_size; x++) {
            for (int y = -half_patch_size; y <= half_patch_size; y++) {
                double error = GetPixelValue(img1, px_ref[i][0] + x, px_ref[i][1] + y)
                             - GetPixelValue(img2, u + x, v + y);
                Eigen::Vector2d J_image_pixel;
                Matrix26d J_pixel_xi;
                J_image_pixel = Eigen::Vector2d(
                    0.5 * (GetPixelValue(img2, u + x + 1, v + y) - GetPixelValue(img2, u + x - 1, v + y)),
                    0.5 * (GetPixelValue(img2, u + x, v + y + 1) - GetPixelValue(img2, u + x, v + y - 1)));
                
                J_pixel_xi(0, 0) = fx * Z_inv;
                J_pixel_xi(0, 1) = 0;
                J_pixel_xi(0, 2) = -fx * X * Z2_inv;
                J_pixel_xi(0, 3) = -fx * X * Y * Z2_inv;
                J_pixel_xi(0, 4) = fx + fx * X * X * Z2_inv;
                J_pixel_xi(0, 5) = -fx * Y * Z_inv;

                J_pixel_xi(1, 0) = 0;
                J_pixel_xi(1, 1) = fy * Z_inv;
                J_pixel_xi(1, 2) = -fy * Y * Z2_inv;
                J_pixel_xi(1, 3) = -fy - fy * Y * Y * Z2_inv;
                J_pixel_xi(1, 4) = fy * X * Y * Z2_inv;
                J_pixel_xi(1, 5) = fy * X * Z_inv;
                
                // 计算 J = J_image_pixel * J_pixel_xi
                Vector6d J = -1.0 * (J_image_pixel.transpose() * J_pixel_xi).transpose();
                // 一整个range的黑塞矩阵 b 和 cost 临时存储 避免写入冲突
                hessian += J * J.transpose();
                bias += -error * J;
                cost_temp += error * error;
            }
        }
    }
    if (cnt_good) {
        unique_lock<mutex> lck(hessian_mutex);
        H += hessian;
        b += bias;
        cost += cost_temp / cnt_good;
    }
}



void DirectPoseEstimationSingleLayer (const cv::Mat &img1, const cv::Mat &img2,
                                      const VecVector2d &px_ref, const vector<double> depth_ref,
                                      Sophus::SE3d &T21) {
    // 初始化
    const int iterations = 10;
    double cost = 0, lastCost = 0;
    JacobianAccumulator jaco_accu(img1, img2, px_ref, depth_ref, T21);

    // 迭代优化循环
    for (int iter = 0; iter < iterations; iter++) {
        jaco_accu.reset();
        // 并行运算
        cv::parallel_for_(cv::Range(0, px_ref.size()), 
                          std::bind(&JacobianAccumulator::accumulate_jacobian, &jaco_accu, 
                          std::placeholders::_1));
        
        // 同步 H 和 b
        Matrix6d H = jaco_accu.hessian();
        Vector6d b = jaco_accu.bias();
        
        // 求解 H * dx = b
        Vector6d update = H.ldlt().solve(b);
        T21 = Sophus::SE3d::exp(update) * T21;
        cost = jaco_accu.cost_func();

        // 退出条件检查
        if (std::isnan(update[0])){
            cout << "update is nan" << endl;
            break;
        }
        if (iter > 0 && cost > lastCost) {
            cout << "cost increased: " << cost << " , " << lastCost << endl;
            break;
        }
        if (update.norm() < 1e-2) {
            cout << "Comverged!" << endl;
            break;
        }

        lastCost = cost;
        cout << "iteration: " << iter << ", cost: " << cost << endl;
    }

    // 可视化结果
    cout << "T21 = \n" << T21.matrix() << endl;
    cv::Mat img2_show;
    cv::cvtColor(img2, img2_show, cv::COLOR_GRAY2BGR);
    VecVector2d projection = jaco_accu.projected_points();
    for (int i = 0; i < px_ref.size(); ++i) {
        auto p_ref = px_ref[i];
        auto p_cur = projection[i];
        if(p_cur[0] > 0 && p_cur[1] > 0) {
            cv::circle(img2_show, cv::Point2f(p_cur[0], p_cur[1]), 2, cv::Scalar(0, 250, 0), 2);
            cv::line(img2_show, cv::Point2f(p_ref[0], p_ref[1]), cv::Point2f(p_cur[0], p_cur[1]), cv::Scalar(0, 250, 0));
        }
    }
    cv::imshow("current", img2_show);
    cv::waitKey(0);                                
}

void DirectPoseEstimationMultiLayer (const cv::Mat &img1, const cv::Mat &img2,
                                      const VecVector2d &px_ref, const vector<double> depth_ref,
                                      Sophus::SE3d &T21) {
    // 图像金字塔参数初始化
    int pyramids = 4;
    double pyramid_scale = 0.5;
    double scales[] = {1, 0.5, 0.25, 0.125};
    
    // 自底向上 创建 图像金字塔
    vector<cv::Mat> pyr1, pyr2;
    for (int i = 0; i < pyramids; i++) {
        if(i == 0) {
            pyr1.push_back(img1);
            pyr2.push_back(img2);
        } else {
            cv::Mat img1_pyr, img2_pyr;
            cv::resize(pyr1[i - 1], img1_pyr, 
                cv::Size(pyr1[i - 1].cols * pyramid_scale, pyr1[i - 1].rows * pyramid_scale));
            cv::resize(pyr2[i - 1], img2_pyr, 
                cv::Size(pyr2[i - 1].cols * pyramid_scale, pyr2[i - 1].rows * pyramid_scale));
            pyr1.push_back(img1_pyr);
            pyr2.push_back(img2_pyr);
        }
    }

    // 自顶向下 逐层 调用 DirectPoseEstimationSingleLayer
    double fxG = fx, fyG = fy, cxG = cx, cyG = cy;
    for (int level = pyramids - 1; level >= 0; level--) {
        VecVector2d px_ref_pyr;
        for (auto &px: px_ref) px_ref_pyr.push_back(scales[level] * px);

        cout << level << endl;
        fx = fxG * scales[level];
        fy = fyG * scales[level];
        cx = cxG * scales[level];
        cy = cyG * scales[level];
        DirectPoseEstimationSingleLayer(pyr1[level], pyr2[level], px_ref_pyr, depth_ref, T21);
    }


}