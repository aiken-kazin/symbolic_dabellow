# -*- coding: utf-8 -*-
import copy
import dwutil.conversion

def dict_intersect(*dicts):
    """Build the intersection of several dictionaries,
    consisting of all key-value pairs that are equal across all
    provided dictionaries."""
    if len(dicts) <= 0:
        return {}

    intersected_dict = {}
    shared_keys = set(dicts[0].keys())
    shared_keys.intersection_update(*dicts[1:])
    for key in shared_keys:
        val = dicts[0][key]
        if all(d[key] == val for d in dicts[1:]):
            intersected_dict[key] = val
    return intersected_dict


def dict_from_file(file_name, prefix = "", comments = "#", header_only = False, try_type_inference = True, defaults = {}):
    cdict = copy.copy(defaults)
    with open(file_name, 'r') as file:
        line = file.readline()
        while line:
            if len(prefix) <= 0 or line.startswith(prefix):
                line = line[len(prefix):]
                if comments != "":
                    # check for comment
                    commentStartIndex = line.find(comments)
                    if commentStartIndex >= 0:
                        line = line[:commentStartIndex]
                        
                # line contains entry
                keyValueSepIndex = line.find(':')
                if keyValueSepIndex >= 0:
                    # otherwise no valid entry, skip
                    key = line[:keyValueSepIndex].strip()
                    value = line[keyValueSepIndex + 1 :].strip()
                    if try_type_inference:
                        value = dwutil.conversion.autoconvert_from_str(value)
                    
                    cdict[key] = value
            elif header_only:
                break
            
            line = file.readline()
        
    return cdict
    
def dict_to_file(cdict, file_name, prefix = ""):
    with open(file_name, 'w') as file:
        for key, value in cdict.items():
            file.write(f"{prefix}{key}: {value}".replace('\n', '\\n') + "\n")

