# Runtime only: OpenVINO, OpenCV and NumPy. No PyTorch, as on a deployed device.
FROM python:3.12-slim
RUN pip install --no-cache-dir openvino==2026.5.1 opencv-python-headless numpy
COPY bench.py /bench.py
ENTRYPOINT ["python", "/bench.py"]
