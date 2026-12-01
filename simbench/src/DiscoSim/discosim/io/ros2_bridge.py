"""ZeroMQ -> ROS 2 bridge (run where ROS 2 / rclpy is installed; not part of the Windows conda env).

  python -m discosim.io.ros2_bridge --zmq tcp://<host>:5556
Publishes: /discosim/camera/rgb (sensor_msgs/Image rgb8), /discosim/camera/depth (32FC1), /discosim/camera/thermal (32FC1),
/discosim/<radar>/points (sensor_msgs/PointCloud2: x,y,z,v,snr), /discosim/<radar>/range_doppler (32FC1 image),
/discosim/har (std_msgs/String JSON). Message schema: discosim.io.streaming.TOPICS."""
import argparse, json
import numpy as np


def main():
    import zmq, rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image, PointCloud2, PointField
    from std_msgs.msg import String
    ap = argparse.ArgumentParser(); ap.add_argument("--zmq", default="tcp://localhost:5556"); a = ap.parse_args()
    rclpy.init(); node = Node("discosim_bridge"); pubs = {}
    sock = zmq.Context.instance().socket(zmq.SUB); sock.connect(a.zmq); sock.setsockopt(zmq.SUBSCRIBE, b"")

    def pub(topic, typ):
        if topic not in pubs: pubs[topic] = node.create_publisher(typ, topic, 10)
        return pubs[topic]

    def image(arr, enc):
        m = Image(); m.height, m.width = arr.shape[:2]; m.encoding = enc
        m.step = arr.strides[0]; m.data = arr.tobytes(); m.header.frame_id = "discosim"; return m

    while rclpy.ok():
        parts = sock.recv_multipart(); topic = parts[0].decode(); hdr = json.loads(parts[1])
        arrs = {d["name"]: np.frombuffer(b, d["dtype"]).reshape(d["shape"]) for d, b in zip(hdr["arrays"], parts[2:])}
        if topic == "camera/rgb": pub("/discosim/camera/rgb", Image).publish(image(arrs["image"], "rgb8"))
        elif topic in ("camera/depth", "camera/thermal"):
            k = topic.split("/")[1]; pub(f"/discosim/camera/{k}", Image).publish(image(arrs[k].astype(np.float32), "32FC1"))
        elif topic.startswith("radar/"):
            name = topic.split("/")[1]; pts = arrs["points"][:, :5].astype(np.float32)
            pc = PointCloud2(); pc.header.frame_id = "discosim"; pc.height = 1; pc.width = len(pts)
            pc.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate("x y z v snr".split())]
            pc.point_step = 20; pc.row_step = 20 * len(pts); pc.data = pts.tobytes(); pc.is_dense = True
            pub(f"/discosim/{name}/points", PointCloud2).publish(pc)
            pub(f"/discosim/{name}/range_doppler", Image).publish(image(arrs["rd_db"].astype(np.float32), "32FC1"))
        elif topic == "har":
            pub("/discosim/har", String).publish(String(data=json.dumps({**hdr, "probs": arrs["probs"].tolist()})))


if __name__ == "__main__":
    main()
