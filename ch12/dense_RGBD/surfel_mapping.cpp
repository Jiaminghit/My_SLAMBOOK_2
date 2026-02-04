#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <pcl/io/pcd_io.h>
#include <pcl/visualization/pcl_visualizer.h>

#include <pcl/kdtree/kdtree_flann.h>

#include <pcl/surface/mls.h>
#include <pcl/surface/surfel_smoothing.h>
#include <pcl/surface/gp3.h>

using namespace std;

typedef pcl::PointXYZRGB PointT;
typedef pcl::PointCloud<PointT> PointCloud;
typedef pcl::PointCloud<PointT>::Ptr PointCloudPtr;

typedef pcl::PointXYZRGBNormal SurfelT;
typedef pcl::PointCloud<SurfelT> SurfelCloud;
typedef pcl::PointCloud<SurfelT>::Ptr SurfelCloudPtr;

// 使用 MLS 进行平滑并计算法线
SurfelCloudPtr reconstructSurface(const PointCloudPtr &input, float radius, int polynomial_order) {
    pcl::MovingLeastSquares<PointT, SurfelT> mls;
    pcl::search::KdTree<PointT>::Ptr tree = make_shared<pcl::search::KdTree<PointT>>();
    mls.setSearchMethod(tree);
    mls.setSearchRadius(radius);
    mls.setComputeNormals(true);
    mls.setSqrGaussParam(radius * radius);
    mls.setPolynomialOrder(polynomial_order);
    mls.setInputCloud(input);
    SurfelCloudPtr output = make_shared<pcl::PointCloud<SurfelT>>();
    mls.process(*output);
    return output;
}

pcl::PolygonMeshPtr triangulateMesh(const SurfelCloudPtr &surfels) {
    // 创建 KdTree 实例指针
    auto tree = make_shared<pcl::search::KdTree<SurfelT>>();
    tree->setInputCloud(surfels);
    // 创建 三角化(GP3) 实例指针
    pcl::GreedyProjectionTriangulation<SurfelT> gp3;
    auto triangles = make_shared<pcl::PolygonMesh>();

    // 设定连接距离
    gp3.setSearchRadius(0.05);

    // 设定适应性密度
    gp3.setMu(2.5);
    // 设定邻居数量上限
    gp3.setMaximumNearestNeighbors(100);
    // 几何约束 45度 10度 120度
    gp3.setMaximumSurfaceAngle(M_PI / 4);
    gp3.setMinimumAngle(M_PI / 18);
    gp3.setMaximumAngle(2 * M_PI / 3);

    // 法线一致
    gp3.setNormalConsistency(true);

    // 三角化重建
    gp3.setInputCloud(surfels);
    gp3.setSearchMethod(tree);
    gp3.reconstruct(*triangles);

    return triangles;
}

int main(int argc, char **argv) {
    // 加载点云
    auto cloud = make_shared<PointCloud>();
    if (argc == 0 || pcl::io::loadPCDFile(argv[1], *cloud)) {
        cerr << "failed to load point cloud ..." << endl;
        return 1;
    }
    cout << "point cloud loaded, points " << cloud->points.size() << endl;

    // 使用 mls 计算面元
    cout << "computing normals ..." << endl;
    double mls_radius = 0.05, polynomial_order = 2;
    auto surfels = reconstructSurface(cloud, mls_radius, polynomial_order);

    // 使用 GP3 计算面元
    cout << "computing mesh ..." << endl;
    auto mesh = triangulateMesh(surfels);

    cout << "displaying mesh ..." << endl;
    pcl::visualization::PCLVisualizer vis;
    vis.addPolylineFromPolygonMesh(*mesh, "mesh frame");
    vis.addPolygonMesh(*mesh, "mesh");
    vis.resetCamera();
    vis.spin();
}