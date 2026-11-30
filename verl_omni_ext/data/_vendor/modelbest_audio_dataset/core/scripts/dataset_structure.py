from __future__ import annotations
from typing import Dict, List
from modelbest_audio_dataset.core.shared import MBDatasetCenter

def get_dataset_structure() -> Dict[str, Dict[str, Dict[str, List[str]]]]:
    """Get the structure of all available datasets.
    
    Returns:
        A dictionary with the following structure:
        {
            "group_name": {
                "static": {
                    "iterator_name1": ["dataset1", "dataset2", ...],
                    "iterator_name2": ["dataset3", "dataset4", ...]
                },
                "dynamic": {
                    "iterator_name3": ["dataset5", "dataset6", ...],
                    "iterator_name4": ["dataset7", "dataset8", ...]
                }
            }
        }
    """
    structure = {}
    for group_name in sorted(MBDatasetCenter.dataset_group_names):
        group = MBDatasetCenter.get_dataset_group(group_name)
        group_structure = {"static": {}, "dynamic": {}}
        
        # Get static datasets
        for static_iterator_name in sorted(group.static_iterators.keys()):
            static_iterator = group.static_iterators[static_iterator_name]
            static_column_kclass = static_iterator.column_kclass()
            group_structure["static"][static_iterator_name] = sorted(static_column_kclass.available_dataset_names())
            
        # Get dynamic datasets
        for dynamic_iterator_name in sorted(group.dynamic_iterators.keys()):
            dynamic_iterator = group.dynamic_iterators[dynamic_iterator_name]
            dynamic_column_kclass = dynamic_iterator.column_kclass()
            group_structure["dynamic"][dynamic_iterator_name] = sorted(dynamic_column_kclass.available_dataset_names())
            
        structure[group_name] = group_structure
    
    return structure


def print_dataset_structure():
    """Print the dataset structure in a readable format."""
    structure = get_dataset_structure()
    for group_name, group_data in structure.items():
        print(f"\nGroup: {group_name}")
        print("Static Iterators:")
        for iterator_name, datasets in group_data["static"].items():
            print(f"  - {iterator_name}:")
            for dataset in datasets:
                print(f"    * {dataset}")
        print("Dynamic Iterators:")
        for iterator_name, datasets in group_data["dynamic"].items():
            print(f"  - {iterator_name}:")
            for dataset in datasets:
                print(f"    * {dataset}")
