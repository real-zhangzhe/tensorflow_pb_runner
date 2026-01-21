import tensorflow as tf
from tensorflow.core.framework import graph_pb2
from tensorflow.python.tools.optimize_for_inference_lib import optimize_for_inference


pb_path = "./graph_def.pb"
with tf.io.gfile.GFile(pb_path, "rb") as f:
    graph_def = graph_pb2.GraphDef()
    graph_def.ParseFromString(f.read())
input_nodes = []
for node in graph_def.node:
    if node.op == "Placeholder":
        input_nodes.append(node.name)

optimized_graph_def = optimize_for_inference(
    graph_def,
    input_node_names=input_nodes,
    output_node_names=["predicts"],
    placeholder_type_enum=tf.float32.as_datatype_enum,
)
with tf.io.gfile.GFile("graph_def_optim.pb", "wb") as f:
    f.write(optimized_graph_def.SerializeToString())
