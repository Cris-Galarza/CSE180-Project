from setuptools import setup

package_name = 'human_monitor'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Cristian Galarza Torres',
    maintainer_email='you@example.com',
    description='Robot controller to detect if humans moved and estimate their new positions using map, scan, and Nav2.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'warehouse_patrol = human_monitor.warehouse_patrol:main',
            'human_monitor_node = human_monitor.human_monitor_node:main',
        ],
    },
)

