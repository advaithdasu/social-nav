from glob import glob

from setuptools import find_packages, setup

package_name = "contract_checker"
setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/config", glob("config/*")),
        ("share/" + package_name + "/rviz", glob("rviz/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Asserts the sngo2 topic contract (presence and rates)",
    license="Apache-2.0",
    entry_points={"console_scripts": ["check = contract_checker.checker_node:main"]},
)
