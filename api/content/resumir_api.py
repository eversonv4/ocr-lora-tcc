import json
import sys

ESPEC = sys.argv[1]

with open(ESPEC, encoding="utf-8") as f:
    spec = json.load(f)

componentes = spec.get("components", {}).get("schemas", {})

def resolver(obj, prof=0):
    if prof > 6 or not isinstance(obj, dict):
        return obj
    if "$ref" in obj:
        nome = obj["$ref"].split("/")[-1]
        return resolver(componentes.get(nome, {}), prof + 1)
    return obj

def campos(esquema, prof=0):
    esquema = resolver(esquema, prof)
    if not isinstance(esquema, dict):
        return []
    props = esquema.get("properties", {})
    obrig = set(esquema.get("required", []))
    saida = []
    for nome, d in props.items():
        d = resolver(d, prof)
        tipo = d.get("type", "objeto")
        if tipo == "array":
            interno = resolver(d.get("items", {}), prof)
            tipo = f"lista de {interno.get('type', 'objeto')}"
        saida.append((nome, tipo, "sim" if nome in obrig else "nao",
                      d.get("description", "")))
    return saida

for rota, metodos in sorted(spec.get("paths", {}).items()):
    for metodo, info in metodos.items():
        print("=" * 72)
        print(f"{metodo.upper()} {rota}")
        print("=" * 72)
        if info.get("summary"):
            print(f"resumo: {info['summary']}")
        if info.get("description"):
            print(f"descricao: {info['description'].strip()}")

        corpo = info.get("requestBody", {}).get("content", {})
        for mime, d in corpo.items():
            print(f"\nENTRADA ({mime})")
            cs = campos(d.get("schema", {}))
            if cs:
                for n, t, o, desc in cs:
                    print(f"  {n:<22} {t:<22} obrigatorio={o}  {desc}")
            else:
                print("  sem campos nomeados no esquema")

        print("\nRESPOSTAS")
        for codigo, d in sorted(info.get("responses", {}).items()):
            print(f"  {codigo}: {d.get('description', '')}")
            for mime, dd in d.get("content", {}).items():
                cs = campos(dd.get("schema", {}))
                for n, t, o, desc in cs:
                    print(f"      {n:<20} {t:<20} {desc}")
        print()