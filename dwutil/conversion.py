# -*- coding: utf-8 -*-

import numbers
#import numba

def autoconvert_from_str(s):
    value = s
    if value.lower() in ['true', 'yes']:
        value = True
    elif value.lower() in ['false', 'no']:
        value = False
    else:
        try:
            value = int(value)
        except:
            try:
                value = float(value)
            except:
                pass
    return value

def digits_to_int(digits, base = 10):
    value = 0
    unit = 1
    for x, d in enumerate(digits):
        value += d * unit
        unit *= base
    return value

#@numba.jit
def int_to_digits(i, base = 10, order = None):
    digits = []
    while i > 0:
        digits.append(i % base)
        i //= base
    if order is not None:
        while len(digits) < order:
            digits.append(0)
    return digits

def list_from_str(s, type = str, sep = ",", omit_empty = False):
    strList = s.split(sep)
    if omit_empty:
        strList = [strEntry for strEntry in strList if strEntry != '']
    return [type(strEntry) for strEntry in strList]

def str_join(l, sep = ","):
    try:
        convList = [str(i) for i in l]
        return sep.join(convList)
    except:
        return str(l)

def minstr(obj):
    if isinstance(obj, numbers.Number) and int(obj) == obj:
        return str(int(obj))
    else:
        return str(obj)
