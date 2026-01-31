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