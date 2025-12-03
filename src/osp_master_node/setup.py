from setuptools import find_packages, setup

package_name = 'osp_master_node'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/box_monitor.launch.py']),
    ],
    install_requires=['setuptools', 'ultralytics>=8.0.0'],
    zip_safe=True,
    maintainer='mair',
    maintainer_email='mair@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'box_monitor = osp_master_node.box_monitor_node:main',
        ],
    },
)
