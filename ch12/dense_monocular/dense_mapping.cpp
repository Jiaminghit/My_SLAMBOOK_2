#include <iostream>
#include <vector>
#include <fstream>

#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

using namespace std;
using namespace Eigen;
using Sophus::SE3d;
using namespace cv;

// 重要参数
const int boarder = 20;         // 边缘宽度
const int width = 640;          // 图像宽度
const int height = 480;         // 图像高度
const double fx = 481.2f;       // 相机内参
const double fy = -480.0f;
const double cx = 319.5f;
const double cy = 239.5f;
const int ncc_window_size = 3;    // NCC 取的窗口半宽度
const int ncc_area = (2 * ncc_window_size + 1) * (2 * ncc_window_size + 1); // NCC窗口面积
const double min_cov = 0.1;     // 收敛判定：最小方差
const double max_cov = 10;      // 发散判定：最大方差

// 函数声明
// 读取文件
bool readDatasetFiles(const string &path, vector<string> &color_image_files, vector<SE3d> &poses, Mat &ref_depth);
// 整个深度更新流程
bool update(const Mat &ref, const Mat &curr, const SE3d &T_C_R,
            Mat &depth, Mat &depth_conv2);
// 极线搜索
bool epipolarSearch(const Mat &ref, const Mat &curr, 
                    const SE3d &T_C_R, 
                    const Vector2d &pt_ref, 
                    const double &depth_mu, const double &depth_cov,
                    Vector2d &pt_curr, Vector2d &epipolar_direction);    
// NCC评判
double NCC(const Mat &ref, const Mat &curr, 
           const Vector2d &pt_ref, const Vector2d &pt_curr);
// 更新深度滤波器
bool updateDepthFilter(const Vector2d &pt_ref, const Vector2d &pt_curr, 
                       const SE3d &T_C_R, 
                       const Vector2d &epipolar_direction, 
                       Mat &depth, Mat &depth_cov2);
// 评判深度
void evaluateDepth(const Mat &depth_truth, const Mat &depth_esti);
// 显示深度图
void plotDepthImage(const Mat &depth_truth, const Mat &depth_esti);

// 几个inline函数
// 像素坐标系(u, v) -> 归一化坐标系(x, y, 1)
inline Vector3d px2cam(const Vector2d &px) {
    return Vector3d((px[0] - cx) / fx, (px[1] - cy) / fy, 1);
}
// 相机坐标系(x, y, z) -> 像素坐标系(u, v) 
inline Vector2d cam2px(const Vector3d &P) {
    return Vector2d(fx * P[0] / P[2] + cx, fy * P[1] / P[2] + cy);
}
// 边界保护
inline bool inside(const Vector2d &px) {
    return (px[0] >= boarder && px[0] <= width - boarder && 
            px[1] >= boarder && px[1] <= height - boarder);
}
// 双线性插值
inline double getBilinearInterpolatedValue(const Mat &image, const Vector2d &pt) {
    // 左上角像素
    int y = (int)pt(1, 0);
    int x = (int)pt(0, 0);
    uchar *data = &image.data[y * image.step + x];
    // 双线性插值系数
    double xx = pt(0, 0) - x;
    double yy = pt(1, 0) - y;
    // 插值
    double val = ((1 - xx) * (1 - yy) * (double)data[0] + 
                xx * (1 - yy) * (double)data[1] +
                yy * (1 - xx) * (double)data[image.step] +
                xx * yy * (double)data[image.step + 1]);
    // 归一化
    return  val / 255.0;
}

int main(int argc, char **argv) {
    // 输入检查
    if (argc != 2) {
        cerr << "Usage: dense_mapping path_to_test_dataset" << endl;
        return -1;
    }
    // 从 ./test_data 读取数据
    vector<string> color_image_files;
    vector<SE3d> poses_TWC;
    Mat ref_depth;         // 标准深度图 
    bool flag = readDatasetFiles(argv[1], color_image_files, poses_TWC, ref_depth);
    if (flag == false) {
        cerr << "Reading image files failed!" << endl;
        return -1;
    }
    cout << "read total " << color_image_files.size() << " files." << endl;
    // 第一张图
    Mat ref = imread(color_image_files[0], 0);
    SE3d pose_ref_TWC = poses_TWC[0];
    double init_depth = 3.0;
    double init_cov2 = 3.0;
    Mat depth(height, width, CV_64F, init_depth);           // 初始深度图
    Mat depth_conv2(height, width, CV_64F, init_cov2);      // 初始深度方差图
    
    // 读取每张图片 -> 深度估计 -> 验证深度估计 -> 打印深度图 -> 打印图片
    for (int index = 1; index <= color_image_files.size(); index++) {
        cout << "**** loop " << index << " ****" << endl;
        Mat curr = imread(color_image_files[index], 0);
        if (curr.data == nullptr) continue;
        // 坐标系变换 ： Tci <-c0 = T ci<-w * T w<-c0 =  T ci->w .inverse() * T w<-c0
        SE3d pose_curr_TWC = poses_TWC[index];
        SE3d pose_T_C_R = pose_curr_TWC.inverse() * pose_ref_TWC;
        // 深度估计:
        update(ref, curr, pose_T_C_R, depth, depth_conv2);
        // 验证深度估计
        evaluateDepth(ref_depth, depth);
        // 打印深度图
        plotDepthImage(ref_depth, depth);
        // 打印图片
        imshow("image", curr);
        waitKey(1);
    }

    return 0;
}

bool readDatasetFiles(const string &path, vector<string> &color_image_files, vector<SE3d> &poses, Mat &ref_depth) {
    ifstream fin(path + "/first_200_frames_traj_over_table_input_sequence.txt");
    if (!fin) return false;

    while (!fin.eof()) {
        // 图像文件名 tx, ty, tz, qx, qy, qz, qw 
        string name;
        fin >> name;
        color_image_files.push_back(path + string("/images/") + name);
        
        double data[7];
        for (double &d:data) fin >> d;
        poses.push_back(
            SE3d(Quaterniond(data[6], data[3], data[4], data[5]), Vector3d(data[0], data[1], data[2])));

        if (!fin.good()) break;
    }
    fin.close();

    // 读入深度图(用于验证)
    fin.open(path + "/depthmaps/scene_000.depth");
    if (!fin) return false;
    ref_depth = Mat(height, width, CV_64F);
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            double depth = 0;
            fin >> depth;
            ref_depth.ptr<uchar>(i)[j] = depth / 100.0;
        }
    }
    return true;
}

bool update(const Mat &ref, const Mat &curr, const SE3d &T_C_R,
            Mat &depth, Mat &depth_conv2) {
    #pragma omp parallel for collapse(2)
    for (int x = boarder; x < width - boarder; x++)
    for (int y = boarder; y < height - boarder; y++) {
        // 检验深度是否已经收敛 / 发散
        if(depth_conv2.ptr<double>(y)[x] <= min_cov || 
           depth_conv2.ptr<double>(y)[x] >= max_cov) continue;
        
        // 极线搜索
        Vector2d pt_ref = Vector2d(x, y);
        Vector2d pt_curr;
        Vector2d epipolar_direction;
        bool ret = epipolarSearch(ref, curr, T_C_R, pt_ref, 
                   depth.ptr<double>(y)[x], sqrt(depth_conv2.ptr<double>(y)[x]), 
                   pt_curr, epipolar_direction);
        if (!ret) continue;
        
        // 显示匹配结果


        // 更新深度图
        updateDepthFilter(pt_ref, pt_curr, T_C_R, epipolar_direction, depth, depth_conv2);
    }
}

bool epipolarSearch(const Mat &ref, const Mat &curr, 
                    const SE3d &T_C_R, 
                    const Vector2d &pt_ref, 
                    const double &depth_mu, const double &depth_cov,
                    Vector2d &pt_curr, Vector2d &epipolar_direction) {
    // STEP 1 : 像素坐标转 -> 相机坐标系 -> 单位方向向量
    Vector3d f_ref = px2cam(pt_ref);
    f_ref.normalize();

    // STEP 2 : 3 sigma 原则确定深度 最大值 和 最小值
    double d_max = depth_mu + 3 * depth_cov;
    double d_min = depth_mu - 3 * depth_cov;
    // 检查边界
    if (d_min < 0.1) d_min = 0.1;
    
    // STEP 3 : 投影深度均值点 - 深度最近点 - 深度最远点
    Vector2d px_mean_curr = cam2px(T_C_R * (f_ref * depth_mu));
    Vector2d px_min_curr = cam2px(T_C_R * (f_ref * d_min));
    Vector2d px_max_curr = cam2px(T_C_R * (f_ref * d_max));

    // STEP 4 : 确定极线 epipolar 方向(direction) 半长度(half_length)
    Vector2d epipolar_line = px_max_curr - px_min_curr;
    epipolar_direction = epipolar_line.normalized();
    double half_length = 0.5 * epipolar_line.norm();
    if (half_length > 100) half_length = 100;

    // STEP 5 : 显示极线


    // STEP 6 : 在极线上搜索(以 px_mean_curr 为中心，向两边搜索)，计算 NCC 得分
    double best_ncc = -1.0;
    Vector2d best_px_curr;
    for (double l = -half_length; l <= half_length; l += 0.7) {
        Vector2d px_curr = px_mean_curr + l * epipolar_direction;
        // 检查越界
        if (!inside(px_curr)) continue;
        // 计算待匹配点与参考帧的 NCC
        double ncc = NCC(ref, curr, pt_ref, px_curr);
        if (ncc > best_ncc) {
            best_ncc = ncc;
            best_px_curr = px_curr;
        }
    }
    // 返回结果
    if (best_ncc < 0.85) return false;
    pt_curr = best_px_curr;
    return true;
}

double NCC(const Mat &ref, const Mat &curr, 
           const Vector2d &pt_ref, const Vector2d &pt_curr) {
    // 去均值的 归一化互相关
    // STEP 1：算均值
    double mean_ref = 0;
    double mean_curr = 0;
    vector<double> vals_ref, vals_curr;             // 暂存像素值，避免第二轮重复取值
    for (int x = -ncc_window_size; x <= ncc_window_size; x++)
    for (int y = -ncc_window_size; y <= ncc_window_size; y++) {
        double value_ref = ref.ptr<uchar>(int(y + pt_ref(1, 0)))[int(x + pt_ref(0, 0))] / 255.0;
        mean_ref += value_ref;
        vals_ref.push_back(value_ref);

        double value_curr = 
        getBilinearInterpolatedValue(curr, Vector2d(pt_curr(0, 0) + x, pt_curr(1, 0) + y));
        mean_curr += value_curr;
        vals_curr.push_back(value_curr);
    }
    mean_ref /= ncc_area;
    mean_curr /= ncc_area;

    // STEP 2：计算 0 均值 NCC
    double numerator = 0;
    double demoniator_ref = 0;
    double demoniator_curr = 0;
    for (int i = 0; i < vals_ref.size(); i++) {
        double n = (vals_ref[i] - mean_ref) * (vals_curr[i] - mean_curr);
        numerator += n;
        demoniator_ref += (vals_ref[i] - mean_ref) * (vals_ref[i] - mean_ref);
        demoniator_curr += (vals_curr[i] - mean_curr) * (vals_curr[i] - mean_curr);
    }

    return numerator / sqrt(demoniator_ref * demoniator_curr + 1e-10);

}
// 深度更新滤波器
bool updateDepthFilter(const Vector2d &pt_ref, const Vector2d &pt_curr, 
                       const SE3d &T_C_R, 
                       const Vector2d &epipolar_direction, 
                       Mat &depth, Mat &depth_cov2) {
    // 三角化计算深度
    // STEP 1：像素坐标系 -> 归一化坐标系
    Vector3d f_ref = px2cam(pt_ref);
    f_ref.normalize();
    Vector3d f_curr = px2cam(pt_curr);
    f_curr.normalize();

    // STEP2：解三角化方程：
    // depth_ref * f_ref = depth_curr * R_R_C * f_curr + t_R_C
    // 令 f2 = R_R_C * f_curr
    // depth_ref * f_ref = depth_curr * f2 + t_R_C
    // depth_ref * f_ref - depth_curr * f2 = t_R_C

    // f_ref.T * (depth_ref * f_ref - depth_cpt_refurr * f2) = f_ref.T * t_R_C
    // depth_ref * f_ref.T * f_ref - depth_curr * f_ref.T * f2 = f_ref.T * t_R_C
    // f2.T * (depth_ref * f_ref - depth_curr * f2) = f2.T * t_R_C
    // depth_ref * f2.T * f_ref - depth_curr * f2.T * f2 = f2.T * t_R_C
    // 
    // [f_ref.T * f_ref, -f_ref.T * f2]     [depth_ref]     =   [f_ref.T * t_R_C]
    // [f2.T * f_ref, -f2.T * f2]           [depth_curr]        [f2.T * t_R_C]
    SE3d T_R_C = T_C_R.inverse();
    Vector3d t = T_R_C.translation();
    Vector3d f2 = T_R_C.so3() * f_curr;
    Matrix2d A;
    A(0, 0) = f_ref.dot(f_ref);
    A(0, 1) = -f_ref.dot(f2);
    A(1, 0) = f2.dot(f_ref);
    A(1, 1) = -f2.dot(f2);
    Vector2d b = Vector2d(f_ref.dot(t), f2.dot(t));
    // STEP3：解方程 -> 估计深度值
    Vector2d ans = A.inverse() * b;
    Vector3d x_ref = ans[0] * f_ref;
    Vector3d x_curr = t + ans[1] * f2;
    Vector3d p_esti = (x_ref + x_curr) / 2.0;
    // 算出观测到的深度值 (模长)
    double depth_estimation = p_esti.norm();
    
    // 不确定性分析
    // STEP1：计算初始情况
    Vector3d p = f_ref * depth_estimation;
    Vector3d a = p - t;
    double t_norm = t.norm();
    double a_norm = a.norm();
    double alpha = acos(f_ref.dot(t) / (f_ref.norm() * t_norm));
    double beta = acos(a.dot(-t) / (a_norm * t_norm));
    // 计算扰动情况
    Vector3d f_curr_prime = px2cam(pt_curr + epipolar_direction);
    f_curr_prime.normalize();
    double beta_prime = acos(f_curr_prime.dot(-t) / (f_curr_prime.norm() * t_norm));
    double gamma = M_PI - alpha - beta_prime;
    double p_prime_norm = t_norm * sin(beta_prime) / sin(gamma);
    double d_cov = depth_estimation - p_prime_norm;
    double d_cov2 = d_cov * d_cov;
    // 高斯融合
    // mu_fuse ; cov2_fuse
    double mu = depth.ptr<double>(int(pt_ref(1, 0)))[int(pt_ref(0, 0))];
    double cov2 = depth_cov2.ptr<double>(int(pt_ref(1, 0)))[int(pt_ref(0, 0))];

    double mu_fuse = (d_cov2 * mu + cov2 * depth_estimation) / (cov2 + d_cov2);
    double cov2_fuse = cov2 * d_cov2 / (cov2 + d_cov2);

    depth.ptr<double>(int(pt_ref(1, 0)))[int(pt_ref(0, 0))] = mu_fuse;
    depth_cov2.ptr<double>(int(pt_ref(1, 0)))[int(pt_ref(0, 0))] = cov2_fuse;

    return true;
}

void evaluateDepth(const Mat &depth_truth, const Mat &depth_esti) {
    // 平均误差
    double average_depth_error = 0;
    // 平方误差
    double average_depth_error_sq = 0;
    int cnt_depth_data = 0;
    for (int y = boarder; y < height - boarder; y++)
    for (int x = boarder; x < width - boarder; x++) {
        double truth = depth_truth.ptr<double>(y)[x];
        double esti = depth_esti.ptr<double>(y)[x];
        double error = truth - esti;
        average_depth_error += error;
        average_depth_error_sq += error * error;
        cnt_depth_data++;
    }
    average_depth_error /= cnt_depth_data;
    average_depth_error_sq /= cnt_depth_data;
    cout << "Average depth squared error = " << average_depth_error_sq 
         << ", average depth error: " << average_depth_error << endl;
}

void plotDepthImage(const Mat &depth_truth, const Mat &depth_esti) {
    imshow("depth_truth", depth_truth * 0.4);
    imshow("depth_estimated", depth_esti * 0.4);
    imshow("depth_error", depth_truth - depth_esti);
    waitKey(1);
}