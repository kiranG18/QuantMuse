cmake_minimum_required(VERSION 3.12)
project(quantmuse_gateway)

# Translated comment
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Translated comment
find_package(pybind11 REQUIRED)  # Translated comment
find_package(spdlog REQUIRED)    # Translated comment
find_package(nlohmann_json REQUIRED)  # Translated comment
find_package(Boost REQUIRED COMPONENTS system)  # Boost

# Translated comment
include_directories(${CMAKE_SOURCE_DIR}/include)

# Translated comment
file(GLOB_RECURSE SOURCES "src/*.cpp")

# Translated comment
add_executable(quantmuse_gateway ${SOURCES})

# Translated comment
target_link_libraries(quantmuse_gateway
    PRIVATE
        pybind11::embed
        spdlog::spdlog
        nlohmann_json::nlohmann_json
        Boost::system
        pthread
) 