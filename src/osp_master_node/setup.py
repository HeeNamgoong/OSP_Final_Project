from setuptools import setup

package_name = 'osp_master_node'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/box_monitor.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    author='mair',
    author_email='mair@example.com',
    description='YOLO box monitor and stack orchestrator',
    license='BSD-3-Clause',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'box_monitor = osp_master_node.box_monitor_node:main',
        ],
    },
)
