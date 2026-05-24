rm -rf build
mkdir build
cd build
cmake ..
make -j
cd ..
mv build/_C.cpython-310-x86_64-linux-gnu.so .