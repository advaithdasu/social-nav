from setuptools import setup

setup(
    name="socialnav_ros",
    version="0.1.0",
    packages=["socialnav_ros"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/socialnav_ros"]),
        ("share/socialnav_ros", ["package.xml"]),
        ("share/socialnav_ros/launch", ["launch/navigation.launch.py"]),
        ("share/socialnav_ros/config", ["config/params.yaml"]),
    ],
    install_requires=["setuptools"],
    license="MIT",
    entry_points={"console_scripts": [
        "client = socialnav_ros.client_node:main",
        "follower = socialnav_ros.follower_node:main",
        "overlay = socialnav_ros.overlay_node:main",
    ]},
)
