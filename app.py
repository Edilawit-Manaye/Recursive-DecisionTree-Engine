import streamlit as st
import numpy as np
import pickle
class Node:
    def __init__(self, feature_index=None, threshold=None, left=None, right=None, value=None):
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf_node(self):
        return self.value is not None

class DecisionTreeClassifierFromScratch:
    def __init__(self, max_depth=10, min_samples_split=2, criterion='gini'):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion
        self.root = None

    def _traverse_tree(self, x, node):
        if node.is_leaf_node():
            return node.value
        if x[node.feature_index] <= node.threshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)

    def predict(self, X):
        return np.array([self._traverse_tree(x, self.root) for x in X])


@st.cache_resource
def load_expert_system():
    try:
        with open('wine_decision_tree_model.pkl', 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        st.error("Deployment Error: Model artifact not found.")
        return None


def main():
    st.set_page_config(page_title="Wine Expert System", page_icon="🍷")
    
    st.title(" Wine Recognition Expert System")
    st.markdown("""
    This system utilizes a **custom-implemented Decision Tree Classifier** to determine the cultivar origin of a wine 
    sample based on its chemical profile. The underlying model was built from the ground up using 
    **Information Entropy** as the primary splitting criterion.
    """)

    data_package = load_expert_system()
    if not data_package:
        return

    model = data_package['model']
    feature_names = data_package['feature_names']


    st.sidebar.header(" Chemical Analysis Input")
    st.sidebar.info("Adjust the sliders to represent the laboratory results of the wine sample.")
    
    inputs = []
    ranges = {
        "Alcohol": (11.0, 15.0, 13.0),
        "Malic_Acid": (0.7, 5.8, 2.3),
        "Ash": (1.3, 3.3, 2.3),
        "Ash_Alcalinity": (10.0, 30.0, 19.0),
        "Magnesium": (70.0, 162.0, 99.0),
        "Total_Phenols": (0.9, 3.9, 2.3),
        "Flavanoids": (0.3, 5.1, 2.0),
        "Nonflavanoid_Phenols": (0.1, 0.7, 0.3),
        "Proanthocyanins": (0.4, 3.6, 1.6),
        "Color_Intensity": (1.2, 13.0, 5.0),
        "Hue": (0.4, 1.8, 0.9),
        "OD280_OD315": (1.2, 4.0, 2.6),
        "Proline": (270.0, 1680.0, 746.0)
    }

    for feature in feature_names:
        min_v, max_v, def_v = ranges.get(feature, (0.0, 100.0, 10.0))
        val = st.sidebar.slider(feature.replace("_", " "), min_v, max_v, def_v)
        inputs.append(val)

    
    st.divider()
    if st.button("Analyze Wine Sample", type="primary"):
        query = np.array([inputs])
        prediction = model.predict(query)[0]
        
       
        cultivar_info = {
            1: {"name": "Barolo", "origin": "Italy", "desc": "High alcohol and tannin content."},
            2: {"name": "Grignolino", "origin": "Italy", "desc": "Light body with high acidity."},
            3: {"name": "Barbera", "origin": "Italy", "desc": "Deep color, low tannin, high acidity."}
        }
        
        target = cultivar_info.get(prediction, {"name": "Unknown", "origin": "Unknown", "desc": ""})
        
        st.subheader("Classification Result")
        st.success(f"### Predicted Cultivar: **{target['name']}**")
        st.write(f"**Origin:** {target['origin']}")
        st.write(f"**Characteristics:** {target['desc']}")
        st.balloons()

if __name__ == "__main__":
    main()