#include <opencv2/opencv.hpp>
#include <string>
#include <Eigen/Core>
#include <Eigen/Dense>
using namespace std;
using namespace cv;

string file_1 = "./LK1.png";
string file_2 = "./LK2.png";

class OpticalFlowTracker {
public:
    OpticalFlowTracker(
        const Mat &img1_,
        const Mat &img2_,
        const vector<KeyPoint> &kp1_,
        vector<KeyPoint> &kp2_,
        vector<bool> &success_,
        bool inverse_ = true, bool has_initial_ = false
    ) : img1(img1_), img2(img2_), kp1(kp1_), kp2(kp2_), success(success_), inverse(inverse_), has_initial(has_initial_) {}

    void calculateOpticalFlow(const Range &range);

private:
    const Mat &img1;
    const Mat &img2;
    const vector<KeyPoint> &kp1;
    vector<KeyPoint> &kp2;
    vector<bool> &success;
    bool inverse = true;
    bool has_initial = false;
};

void OpticalFlowSingleLevel(
    const Mat &img1, const Mat &img2, 
    const vector<KeyPoint> &kp1, vector<KeyPoint> &kp2,
    vector<bool> &success,
    bool inverse = false, bool has_initial = false );

void OpticalFlowMultiLevel(
    const Mat &img1, const Mat &img2, 
    const vector<KeyPoint> &kp1, vector<KeyPoint> &kp2,
    vector<bool> &success,
    bool inverse);

inline float GetPixelValue( const Mat &img, float x, float y) {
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
    Mat img1 = imread(file_1, 0);
    Mat img2 = imread(file_2, 0);

    vector<KeyPoint> kp1;
    Ptr<GFTTDetector> detector = GFTTDetector::create(500, 0.01, 20);
    detector->detect(img1, kp1);

    // 使用OpenCV自带的LK光流法
    vector<Point2f> pt1, pt2;
    for (auto &kp: kp1) pt1.push_back(kp.pt);
    vector<uchar> status;
    vector<float> error;
    calcOpticalFlowPyrLK(img1, img2, pt1, pt2, status, error);

    // 使用 单层 single level 的 LK 法
    vector<KeyPoint> kp2_single;
    vector<bool> kp2_success;
    OpticalFlowSingleLevel(img1, img2, kp1, kp2_single, kp2_success);

    // 使用 多层 multi levels 的 LK 法
    vector<KeyPoint> kp2_multi;
    vector<bool> kp2_success_multi;
    OpticalFlowMultiLevel(img1, img2, kp1, kp2_multi, kp2_success_multi, true);

    // 集中绘图
    // 绘制 OpenCV 自带的光流法跟踪出的图
    Mat img2_CV;
    cvtColor(img2, img2_CV, COLOR_GRAY2BGR);
    for (int i = 0; i < pt2.size(); i++) {
        if(status[i]) {
            circle(img2_CV, pt2[i], 2, Scalar(0, 250, 0), 2);
            line(img2_CV, pt1[i], pt2[i], Scalar(0, 250, 0));
        }
    }
    imshow("tracked by opencv", img2_CV);
    // 绘制单层 single level 的 LK 法跟踪出的图
    Mat img2_single;
    cvtColor(img2, img2_single, COLOR_GRAY2BGR);
    for (int i = 0; i < kp2_single.size(); i++) {
        if (kp2_success[i]) {
            circle(img2_single, kp2_single[i].pt, 2, Scalar(0, 250, 0), 2);
            line(img2_single, kp1[i].pt, kp2_single[i].pt, Scalar(0, 250, 0));
        }
    }
    imshow("tracked single level", img2_single);

    // 绘制多层 multi levels 的 LK 法跟踪出的图
    Mat img2_multi;
    cvtColor(img2, img2_multi, COLOR_GRAY2BGR);
    for (int i = 0; i < kp2_multi.size(); i++) {
        if (kp2_success_multi[i]) {
            circle(img2_multi, kp2_multi[i].pt, 2, Scalar(0, 250, 0), 2);
            line(img2_multi, kp1[i].pt, kp2_multi[i].pt, Scalar(0, 250, 0));
        }
    }
    imshow("tracked multi levels", img2_multi);

    waitKey(0);
}

void OpticalFlowSingleLevel(
    const Mat &img1, const Mat &img2, 
    const vector<KeyPoint> &kp1, vector<KeyPoint> &kp2,
    vector<bool> &success,
    bool inverse, bool has_initial ) {
    kp2.resize(kp1.size());
    success.resize(kp1.size());
    OpticalFlowTracker tracker(img1, img2, kp1, kp2, success, inverse, has_initial);
    parallel_for_(Range(0, kp1.size()), bind(&OpticalFlowTracker::calculateOpticalFlow, &tracker, placeholders::_1));
}

void OpticalFlowMultiLevel(
    const Mat &img1, const Mat &img2, 
    const vector<KeyPoint> &kp1, vector<KeyPoint> &kp2,
    vector<bool> &success,
    bool inverse) {
    // 初始参数
    int pyramids = 4;
    double pyramid_scale = 0.5;
    double scales[] = {1.0, 0.5, 0.25, 0.125};

    // 构建 4 层图像金字塔
    vector<Mat> pyr1, pyr2;
    for(int i = 0; i < pyramids; i++) {
        if (i == 0) {
            pyr1.push_back(img1);
            pyr2.push_back(img2);
        } else {
            Mat img1_pyr, img2_pyr;
            resize(pyr1[i - 1], img1_pyr, 
                Size(pyr1[i - 1].cols * pyramid_scale, pyr1[i - 1].rows * pyramid_scale));
            resize(pyr2[i - 1], img2_pyr, 
                Size(pyr2[i - 1].cols * pyramid_scale, pyr2[i - 1].rows * pyramid_scale));
            pyr1.push_back(img1_pyr);
            pyr2.push_back(img2_pyr);
        }
    }

    // 将特征点映射到第一层
    vector<KeyPoint> kp1_pyr, kp2_pyr;
    for (auto &kp : kp1) {
        auto kp_top = kp;
        kp_top.pt *= scales[pyramids - 1];
        kp1_pyr.push_back(kp_top);
        kp2_pyr.push_back(kp_top);
    }

    // 每一层都用 single level LK
    for (int level = pyramids - 1; level >= 0; level--) {
        success.clear();
        // 先检测第 0 层
        OpticalFlowSingleLevel(pyr1[level], pyr2[level], kp1_pyr, kp2_pyr, success, inverse, true);
        // 再检测下面的层
        if (level > 0) {
            for (auto &kp : kp1_pyr) kp.pt /= pyramid_scale;
            for (auto &kp : kp2_pyr) kp.pt /= pyramid_scale;
        }
    }
    for ( auto &kp : kp2_pyr ) kp2.push_back(kp);
} 

void OpticalFlowTracker::calculateOpticalFlow(const Range &range) {
    int half_patch_size = 4;
    int iterations = 10;
    for (size_t i = range.start; i < range.end; i++) {
        auto kp = kp1[i];
        double dx = 0, dy = 0;
        if (has_initial) {
            dx = kp2[i].pt.x - kp.pt.x;
            dy = kp2[i].pt.y - kp.pt.y;
        }

        double cost = 0, lastCost = 0;
        bool succ = true;

        // Gaussian-Newton法
        Eigen::Matrix2d H = Eigen::Matrix2d::Zero();
        Eigen::Vector2d b = Eigen::Vector2d::Zero();
        Eigen::Vector2d J;
        for(int iter = 0; iter < iterations; iter++ ) {
            if(inverse == false) {
                H = Eigen::Matrix2d::Zero();;
                b = Eigen::Vector2d::Zero();
            } else {
                b = Eigen::Vector2d::Zero();
            }

            cost = 0;

            for (int x = -half_patch_size; x < half_patch_size; x++) {
                for (int y = -half_patch_size; y < half_patch_size; y++) {
                    double error = GetPixelValue(img1, kp.pt.x + x, kp.pt.y + y) 
                                   - GetPixelValue(img2, kp.pt.x + dx, kp.pt.y + dy);
                    if (inverse == false) {
                        J = - 1.0 * Eigen::Vector2d
                        (0.5 * (GetPixelValue(img2, kp.pt.x + x + dx + 1, kp.pt.y + y + dy) 
                        - GetPixelValue(img2, kp.pt.x + x + dx - 1, kp.pt.y + y + dy)), 
                        0.5 * (GetPixelValue(img2, kp.pt.x + x + dx, kp.pt.y + y + dy + 1) 
                        - GetPixelValue(img2, kp.pt.x + x + dx, kp.pt.y + y + dy - 1))); 
                    } else if (iter == 0){
                        J = - 1.0 * Eigen::Vector2d
                        (0.5 * (GetPixelValue(img1, kp.pt.x + x + 1, kp.pt.y + y) 
                        - GetPixelValue(img1, kp.pt.x + x - 1, kp.pt.y + y)), 
                         0.5 * (GetPixelValue(img1, kp.pt.x + x, kp.pt.y + y + 1) 
                        - GetPixelValue(img1, kp.pt.x + x, kp.pt.y + y - 1)));
                    }
                    b += -error * J;
                    cost += error * error;
                    if (inverse == false || iter == 0) {
                        H += J * J.transpose();
                    }
                }
            }
            // 计算 H * dx = b
            Eigen::Vector2d update = H.ldlt().solve(b);
            
            // 退出条件
            if (std::isnan(update[0])) {
                cout << "update is nan" << endl;
                succ = false;
                break;
            }
            
            if (iter > 0 && cost > lastCost) break;

            // 更新 dx, dy
            dx += update[0];
            dy += update[1];
            lastCost = cost;
            succ = true;
            
            // 退出条件
            if (update.norm() < 1e-2) break;
        }
        // 更新写入参数
        success[i] = succ;
        kp2[i].pt = kp.pt + Point2f(dx, dy);

    }
}