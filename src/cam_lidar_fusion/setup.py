from setuptools import setup
import os
from glob import glob

package_name = 'cam_lidar_fusion'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # (옵션) 추후 launch 파일을 만들 경우 아래 주석 해제
        # ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@todo.todo',
    description='Camera and LiDAR Fusion package using YOLO and Obstacle Detector',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # 명령어 이름 = 패키지명.파일명:함수명
            'fusion_node = cam_lidar_fusion.fusion_node:main',
        ],
    },
)