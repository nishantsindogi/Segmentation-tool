import json
import re

# === Parses multi-line class list to class names and indices ===
def parse_class_list(class_list_string):
    """
    Parses class list string to extract class names and indices.
    Expects format like: Bird (0): animal--bird has instances:
    """
    class_names = []
    pattern = re.compile(r"^(.*?)\s*\(\s*(\d+)\s*\):\s*(.*?)\s+has instances:")
    for line in class_list_string.strip().split('\n'):
        line = line.strip()
        if not line:
            continue
        match = pattern.match(line)
        if match:
            class_index = int(match.group(2))
            class_name = match.group(3).strip()
            class_names.append((class_name, class_index))
        else:
            print(f"Warning: Could not parse class line: '{line}'")

    class_names.sort(key=lambda x: x[1])
    names_only = [name for name, _ in class_names]
    class_to_index = {name: idx for idx, name in enumerate(names_only)}
    return names_only, class_to_index

# === EXAMPLE USAGE ===
CLASS_LIST_STRING = """
Bird (0): animal--bird           has instances:
Cow (1): animal--cow             has instances:
Sheep (2): animal--sheep         has instances:
Person (3): human--person        has instances:
Tree (4): nature--tree           has instances:
"""

if __name__ == "__main__":
    class_names, class_to_index = parse_class_list(CLASS_LIST_STRING)
    print("Class Names:", class_names)
    print("Class to Index Map:", class_to_index)

    # Example export to YOLO class list
    with open("classes.txt", "w") as f:
        for name in class_names:
            f.write(name + "\n")
    print("Saved to classes.txt")
