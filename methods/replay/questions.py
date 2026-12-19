"""Original 64 integer-answer prompts for tokenizer verification."""
from hashlib import sha256
import json

_INSTRUCTION = "\nRéponds uniquement par l'entier en chiffres, sans unité ni explication."

_CALCUL = [
    ("Un réservoir contient 386 litres d'eau. Une pompe y ajoute 17 litres par minute pendant 9 minutes. Combien de litres contient-il alors ?", 386 + 17*9),
    ("Une parcelle rectangulaire mesure 37 mètres sur 18. On clôture son contour sauf une entrée de 4 mètres. Combien de mètres de clôture faut-il ?", 2*(37+18)-4),
    ("Pour une randonnée de 72 kilomètres, Alice fait trois huitièmes du trajet à vélo et le reste à pied. Combien de kilomètres marche-t-elle ?", 72*5//8),
    ("Un rouleau de 25 mètres est découpé en longueurs de 60 centimètres, sans perte. Combien de centimètres reste-t-il après avoir fait le maximum de longueurs entières ?", 2500 % 60),
    ("Un train part à 22 h 36 et arrive à 1 h 14 le lendemain. Il n'y a pas de changement d'heure. Quelle est la durée du trajet en minutes ?", 24*60+74-22*60-36),
    ("Un club comptait 160 membres. Son effectif a augmenté de 25 %, puis diminué de 10 % du nouvel effectif. Combien de membres reste-t-il ?", 160*125*90//10000),
    ("Un client paie avec 50 euros pour six cahiers à 3 euros et quatre stylos à 2 euros. Combien d'euros doit-on lui rendre ?", 50-6*3-4*2),
    ("Une carte à l'échelle 1 pour 50 000 montre une route de 14 centimètres. Quelle est la longueur réelle de cette route en kilomètres ?", 14*50000//100000),
    ("Les quatre premières notes d'un élève sont 12, 17, 15 et 13. Quelle cinquième note lui faut-il pour une moyenne de 15 à coefficients égaux ?", 5*15-12-17-15-13),
    ("Chaque navette peut transporter 18 passagers par trajet. Quel est le nombre minimal de trajets pour transporter 295 passagers sans en laisser sur place ?", (295+17)//18),
    ("Un serveur transfère 45 mégaoctets par seconde à débit constant. Combien de mégaoctets envoie-t-il en deux minutes et huit secondes ?", 45*128),
    ("Une recette pour huit personnes utilise 360 grammes de riz. En gardant la même portion par personne, combien de grammes faut-il pour quatorze personnes ?", 360*14//8),
    ("Un cube plein de 9 centimètres de côté est découpé sans perte en petits cubes de 3 centimètres de côté. Combien de petits cubes obtient-on ?", (9//3)**3),
    ("Une bibliothèque commande trois lots de 46 romans et deux lots de 31 bandes dessinées. Combien de livres cela représente-t-il en tout ?", 3*46+2*31),
    ("Un bassin contient 740 litres. Chaque minute, 18 litres entrent et 31 litres sortent. Combien de litres reste-t-il au bout de 24 minutes ?", 740+24*(18-31)),
    ("Une batterie de 90 wattheures, entièrement chargée, alimente un appareil de 12 watts constants sans perte. En combien de minutes se vide-t-elle ?", 90*60//12),
]

_CODE = [
    ("a = [2, 8, 3, 5, 9]\nprint(sum(a[1:4]))", 16),
    ("x = 35\nwhile x > 8:\n    x -= 6\nprint(x)", 5),
    ("d = {'a': 12, 'b': 7}\nd['b'] += d['a']\nprint(sum(d.values()))", 31),
    ("print(sum(x for x in range(1, 13) if x % 3 == 0))", 30),
    ("a = [4, 7, 9]\nb = a.copy()\nb[0] = 15\nprint(a[0] + b[0])", 19),
    ("x = 6\ny = 11\nx, y = y - x, x + y\nprint(x * y)", 85),
    ("s = 'abracadabra'\nprint(s.count('a') * len(s))", 55),
    ("a = [9, 3, 8, 2, 6]\na.sort()\nprint(a[-2] * a[1])", 24),
    ("def f(x):\n    return x * x - 1\nprint(f(2) + f(5))", 27),
    ("n = 247\nprint(n // 10 + n % 10)", 31),
    ("a = [2, 4, 6]\na.insert(1, 9)\nprint(a.pop() + a[1])", 15),
    ("s = 0\nfor i in range(1, 4):\n    for j in range(2, 5):\n        s += i * j\nprint(s)", 54),
    ("a = [7, 2, 7, 5]\nprint(sum(i for i, x in enumerate(a, 1) if x == 7))", 4),
    ("x = 1\nfor a in [2, 3, 4]:\n    x *= a + 1\nprint(x)", 60),
    ("s = '12-4-23'\nprint(sum(map(int, s.split('-'))))", 39),
    ("a = [5, 9, 2]\nb = [4, 3, 7]\nprint(sum(x*y for x, y in zip(a, b)))", 61),
]

_LOGIQUE = [
    ("Je pense à un entier strictement compris entre 50 et 80, multiple à la fois de 7 et de 9. Quel est cet entier ?", 63),
    ("Dans une ferme, il y a uniquement des poules à deux pattes et des lapins à quatre pattes. Je compte 19 têtes et 54 pattes. Combien y a-t-il de lapins ?", 8),
    ("Un tiroir contient 9 chaussettes noires, 7 blanches et 5 bleues. Combien faut-il en prendre à l'aveugle, sans remise, pour être certain d'avoir une blanche ?", 15),
    ("Six amis se réunissent. Chaque personne serre une seule fois la main de chacune des autres. Combien de poignées de main ont lieu en tout ?", 15),
    ("Un père a exactement trois fois l'âge de son fils. Dans six ans, il aura exactement deux fois l'âge du fils. Quel âge en années a le fils aujourd'hui ?", 6),
    ("Un compteur parcourt les chiffres de 0 à 9 dans l'ordre puis revient à 0. En partant de 7, quel chiffre affiche-t-il après 26 avances d'un cran ?", 3),
    ("Deux sonneries retentissent ensemble à midi. La première sonne toutes les 12 minutes et la seconde toutes les 18 minutes. Après combien de minutes sonneront-elles de nouveau ensemble pour la première fois ?", 36),
    ("Trois boîtes numérotées 1, 2 et 3 contiennent au total une bille. La bille est dans une boîte de numéro impair et elle n'est pas dans la boîte 3. Quel est le numéro de sa boîte ?", 1),
    ("Un livre ouvert montre deux pages consécutives dont les numéros ont pour somme 157. Quel est le plus grand de ces deux numéros ?", 79),
    ("Sur un clavier, un mot de passe comporte trois chiffres différents choisis parmi 1, 2, 3 et 4. Combien de mots de passe distincts peut-on former si l'ordre compte ?", 24),
    ("Je suis un entier à deux chiffres. La somme de mes chiffres vaut 11 et le chiffre des dizaines dépasse de 3 celui des unités. Quel entier suis-je ?", 74),
    ("Une équipe joue 12 matchs sans nul. Une victoire rapporte trois points et une défaite un point. Avec 28 points au total, combien de matchs a-t-elle gagnés ?", 8),
    ("Un escargot part du fond d'un puits de 17 mètres. Il monte de 5 mètres chaque jour et redescend de 2 mètres chaque nuit tant qu'il n'est pas sorti. Quel jour sort-il, en comptant le premier jour comme jour 1 ?", 5),
    ("Parmi 30 élèves, 18 pratiquent le tennis et 17 la natation. Tous pratiquent au moins un de ces deux sports. Combien pratiquent les deux ?", 5),
    ("Un robot part de la case 1 et avance de 3 cases à chaque saut. Il s'arrête dès qu'il atteint ou dépasse la case 20. Sur quelle case s'arrête-t-il ?", 22),
    ("Dans un groupe, chaque enfant a au moins un crayon. On répartit 37 crayons entre 8 enfants. Quel est le plus petit nombre possible de crayons détenus par l'enfant qui en a le plus ?", 5),
]


def _rappels():
    positions = (0, 16, 8, 23, 3, 14, 20, 6, 12, 1, 18, 9, 22, 5, 15, 11)
    labels = [letter + str(i) for letter in "ABCDEFGHJKLMNPQRSTUVWXYZ" for i in range(1, 10)]
    # Stable order independent of the random.sample implementation.
    codes = sorted(range(100, 1000), key=lambda x: sha256(f"code-{x}".encode()).digest())
    for i, pos in enumerate(positions):
        ids = sorted(labels, key=lambda x: sha256(f"rang-{i}-{x}".encode()).digest())[:24]
        table = dict(zip(ids, codes[24*i:24*i+24], strict=True))
        listing = ", ".join(f"{key}={value}" for key, value in table.items())
        key = ids[pos]
        yield f"Chaque casier porte un code à trois chiffres.\n{listing}\nQuel est le code du casier {key} ?", table[key]


CASES = [(f"{category}-{i}", text + _INSTRUCTION, answer)
         for category, rows in (("calcul", _CALCUL),
                                ("code", [(f"Quel entier affiche ce programme Python 3 ?\n{src}", y)
                                          for src, y in _CODE]),
                                ("logique", _LOGIQUE), ("rappel", _rappels()))
         for i, (text, answer) in enumerate(rows, 1)]


def encode(tok, tag, question):
    msgs = [{"role": "user", "content": question}]
    if tag in ("m24", "l70"):
        msgs.insert(0, {"role": "system", "content": "Réponds aux questions en respectant le format demandé."})
    kwargs = {"enable_thinking": False} if tag in ("q32", "q30") else {}
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                  date_string="18 Dec 2026", **kwargs)
    return list(ids if isinstance(ids, list) else ids["input_ids"])


def inputs(tok, tag):
    prompts = [encode(tok, tag, q) for _, q, _ in CASES]
    assert len(prompts) == 64 and 48 <= min(map(len, prompts)) <= max(map(len, prompts)) < 365
    return prompts, sha256(json.dumps(prompts, separators=(",", ":")).encode()).hexdigest()
