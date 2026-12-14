def normalisiere_kundenname(name):
    neuer_name = name.title()
    return neuer_name

def test_normalisiere_kundenname():
    namen_test = ["maier", "SCHMIDT", "MuelLER", "bRaUeR", "MUELLER-SCHMIDT"]
    namen_erwartet = ["Maier", "Schmidt", "Mueller", "Brauer", "Mueller-Schmidt"]
    for name_test, name_erwartet in zip(namen_test, namen_erwartet):
        assert normalisiere_kundenname(name_test) == name_erwartet
        