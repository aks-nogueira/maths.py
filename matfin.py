import numpy as np
from numpy.polynomial import Polynomial

class Projeto(object):

    # Função inicializadora
    def __init__(self, fluxo:list, lcm:float, tr:float, tf:float, tmr:float, tma:float = None):
        """
        Args:
            fluxo (list[float]): Fluxo de Caixa
            lcm (float): Lucro Contábil Médio
            tr (float): Taxa de Reinvestimento
            tf (float): Taxa de Financiamento (custo de capital)
            tmr (float): Tempo Máximo de Recuperação
            tma (float): Taxa Mínima de Atratividade
        """
        
        # Taxas
        self.tr = tr
        self.tf = tf
        self.tma = tma

        # Fluxos
        self.fluxo_bruto = fluxo or [0]
        self.fluxo_liquido = self.liquidar(fluxo)

        # Outros atributos
        self.n = len(fluxo)
        self.lcm = lcm
        self.tmr = tmr

        # print("Projeto registrado com sucesso!")


    # Métodos de Update

    def atualizar_fluxos(self, novo_bruto = None):
        if novo_bruto: self.fluxo_bruto = novo_bruto
        self.fluxo_liquido = self.liquidar(self.fluxo_bruto)
        self.n = len(self.fluxo_bruto)


    # Métodos de Construção e Modificação do Fluxo de Caixa
    # Após cada modificação, é necessário atualizar os fluxos bruto e líquido

    def adicionar_fluxo_pontual(self, valor, periodo):
        if valor == 0: return
        self.verificar_duracao(periodo)
        self.fluxo_bruto[periodo] = self.juntar(self.fluxo_bruto[periodo],valor)
        self.atualizar_fluxos()
        # print(self.fluxo_bruto)

    def adicionar_fluxo_uniforme(self, valor, fim, inicio=1):
        if valor == 0: return
        self.verificar_duracao(fim)
        for periodo in np.arange(inicio,fim+1):
            self.fluxo_bruto[periodo] = self.juntar(self.fluxo_bruto[periodo],valor)
        self.atualizar_fluxos()
        # print(self.fluxo_bruto)

    def verificar_duracao(self, periodo):
        if self.n < periodo:
            self.estender(periodo)

    def estender(self, fim):
        while fim >= len(self.fluxo_bruto): self.fluxo_bruto.append(0)
        if len(self.fluxo_bruto) != self.n: self.atualizar_fluxos()
        # print(self.fluxo_bruto)

    def juntar(self, valor1, valor2):
        if type(valor1) == list:
            valor1.append(valor2)
            return valor1
        elif valor1 == 0:
            return valor1 + valor2
        else:
            return [valor1,valor2]


    # Métodos Operadores Financeiros

    def liquidar(self, valores):
        """
        Liquida um valor ou fluxo de caixa combinando lançamentos de mesmo período.

        Args:
            fluxo (list[float]): valor ou fluxo de caixa
        """
        if type(valores) != list: return valores
        return [sum(v) if type(v) == list else v for v in valores]

    def capitalizar(self, valor, taxa, periodos):
        """
        Capitaliza um valor ou lista de valores

        Args:
            valor (float): Valor a capitalizar
            taxa (float): Taxa de capitalização
            periodos (int): número de períodos de capitalização
        """
        return valor * (1+taxa)**periodos

    def descapitalizar(self, valor, taxa, periodos):
        """
        Descapitaliza um valor ou lista de valores

        Args:
            valor (float): Valor a capitalizar
            taxa (float): Taxa de descapitalização
            periodos (int): número de períodos de descapitalização
        """
        return self.capitalizar(valor, taxa, -periodos)

    def acumular(self, valores):
        """
        Acumula uma lista de valores

        Args:
            valores (list[float]): Valor ou lista de valores a acumular
        """
        if type(valores) != list: return valores
        return [sum(valores[:i+1]) for i in range(len(valores))]

    def presente(self, valores, taxa):
        """
        Calcula o valor presente de um valor ou lista de valores

        Args:
            valores (list[float]): valor ou lista de valores a trazer para valor presente
            taxa (float): taxa de descapitalização
        """
        if type(valores) != list: return valores
        return [self.descapitalizar(valor, taxa, periodo) for (periodo,valor) in enumerate(valores)]


    # Métodos de cálculo das Métricas de Análise

    def calcular_vpl(self, taxa):
        """
        Calcula o Valor Presente Líquido do projeto financeiro.

        Args:
            taxa (float): Taxa de descapitalização
        """
        return sum(self.presente(self.fluxo_liquido, taxa))
    
    def calcular_tir(self):
        """
        Calcula a Taxa Interna de Retorno do projeto financeiro.
        """
        p = Polynomial(self.fluxo_liquido[::-1])
        return p.roots().real[abs(p.roots().imag) < 1e-5][0] -1

    def calcular_tirm(self):
        """
        Calcula a Taxa Interna de Retorno Modificada do projeto financeiro.
        """
        vp = sum([self.descapitalizar(valor, self.tf, periodo) if valor < 0 else 0 for (periodo, valor) in enumerate(self.fluxo_liquido)])
        vf = sum([self.capitalizar(valor, self.tr, periodo) if valor > 0 else 0 for (periodo, valor) in enumerate(self.fluxo_liquido)])
        return (-vf/vp)**(1/(self.n-1)) - 1

    def calcular_trc(self):
        """
        Calcula o Tempo de Retorno Contábil do projeto financeiro.
        """
        return abs(self.lcm / self.fluxo_liquido[0])

    def calcular_payback_simples(self):
        """
        Calcula o Tempo de Retorno (Payback) simples do projeto financeiro.
        """
        return np.interp(0, self.acumular(self.fluxo_liquido), range(self.n))

    def calcular_payback_descontado(self):
        """
        Calcula o Tempo de Retorno (Payback) descontado do projeto financeiro.
        """
        return np.interp(0, self.acumular(self.presente(self.fluxo_liquido, self.tf)), range(self.n))


    # Métodos de Avaliação das Métricas de Análise
    # Retornam True para análise favorável e False para análise desfavorável

    def analisar_tudo(self, tma = None):
        """
        Analisa o projeto financeiro pelos métodos VPL, TIR, TIRM, Payback simples e descontado, e TRC.
        Retorna um dict contendo bool de cada método; e um int da quantidade de True

        Args:
            tma (float): Taxa Mínima de Atratividade
        """
        tma = self.verificar_tma(tma)
        resultados = dict(
            vpl = self.analisar_vpl(tma),
            tir = self.analisar_tir(tma),
            tirm = self.analisar_tirm(tma),
            payback_simples = self.analisar_payback_simples(),
            payback_descontado = self.analisar_payback_descontado(),
            trc = self.analisar_trc(tma)
            )
        return resultados, sum(resultados.values())

    def analisar_vpl(self, tma = None):
        return self.calcular_vpl(self.verificar_tma(tma)) > 0
    
    def analisar_tir(self, tma = None):
        return self.calcular_tir() > self.verificar_tma(tma)
    
    def analisar_tirm(self, tma = None):
        return self.calcular_tirm() > self.verificar_tma(tma)
    
    def analisar_trc(self, tma = None):
        return self.calcular_trc() > self.verificar_tma(tma)

    def analisar_payback_simples(self):
        return self.calcular_payback_simples() < self.tmr
    
    def analisar_payback_descontado(self):
        return self.calcular_payback_descontado() < self.tmr
    
    def verificar_tma(self, tma):
        if tma: return tma
        elif self.tma: return self.tma
        else: raise ValueError("Taxa Mínima de Atratividade não especificada")


class CompararProjetos(object):

    def __init__(self, projetos:dict, tma:float = None):
        """
        Args:
            projetos (dict[Projeto]): Dicionário de instâncias da classe Projeto
        """
        if type(projetos) != dict: raise ValueError("Os projetos devem ser especificados por meio de um Dicionário!\n" \
        "Exemplo: projetos = dict( a=Projeto(...), b=Projeto(...), c=Projeto(...) )")

        # Projetos
        self.projetos = projetos

        # Taxas
        self.tma = tma


    # Métodos Operadores Financeiros

    def anualizar(self, valor,periodos,taxa):
        pn = (1+taxa)**periodos
        return valor * taxa * pn / (pn-1)


    # Métodos de extração de dados dos projetos

    def fluxo_liquido(self):
        return dict([ (n,p.fluxo_liquido) for n,p in self.projetos.items() ])


    # Métodos de Comparação de Projetos
    # Retornam dict contendo os valores da métrica de análise para cada projeto

    def comparar_vpl(self, tma):
        # Verificar a duração dos projetos, VPL requer mesma duração
        n = max([p.n for p in self.projetos.values()])
        check_list = [p.n == n for p in self.projetos.values()]
        if False in check_list: return self.comparar_vpla(tma)
        # raise ValueError("Seleção por VPL requer projetos de mesma duração! Para durações diferentes, usar o método VPLa!")
        return dict([ (n, p.calcular_vpl(tma)) for n,p in self.projetos.items() ])

    def comparar_vpla(self, tma):
        return dict([ (n, self.anualizar(p.calcular_vpl(tma), p.n, tma) ) for n,p in self.projetos.items() ])

    def comparar_tir(self):
        return dict([ (n, p.calcular_tir()) for n,p in self.projetos.items() ])
        


    # Métodos de Seleção de Projetos
    # Retornam a key do projeto mais vantajoso para certa métrica de análise
    # A TMA deve ser especificada como argumento, para garantir que seja o MESMO VALOR para todos os projetos

    def selecionar_vpl(self, tma):
        vpl_dict = self.comparar_vpl(tma)
        max_vpl_key = max(vpl_dict, key=vpl_dict.get)
        return max_vpl_key if vpl_dict[max_vpl_key] > 0 else None

    def selecionar_vpla(self, tma):
        vpla_dict = self.comparar_vpla(tma)
        max_vpla_key = max(vpla_dict, key=vpla_dict.get)
        return max_vpla_key if vpla_dict[max_vpla_key] > 0 else None

    def selecionar_tir(self, tma):
        tir_dict = self.comparar_tir()
        max_tir_key = max(tir_dict, key=tir_dict.get)
        return max_tir_key if tir_dict[max_tir_key] > tma else None




# TESTES

def teste_projeto_I():
    """
    Teste de declaração de Projetos I
    Neste teste, crio um projeto P com fluxo bruto e outros atributos explícitos.
    O objetivo deste teste é verificar o funcionamento dos métodos de cálculo
    e análise individual do projeto.
    """
    
    # Teste da classe Projeto
    fluxo = [-118000,5000,[45000,50000],[15000,5000],5000,80000] # R$
    lcm = 30000 # R$
    tr = 0.10
    tf = 0.10
    tmr = 2.5 # anos
    tma = 0.20

    p = Projeto(fluxo,lcm,tr,tf,tmr,tma)

    # Cálculos
    print("\nCÁLCULOS")
    print("fluxo", p.fluxo_bruto)
    print("fluxo", p.fluxo_liquido)
    print("vpl", p.calcular_vpl(tma))
    print("tir", p.calcular_tir())
    print("tirm", p.calcular_tirm())
    print("payback", p.calcular_payback_simples())
    print("payback_desc", p.calcular_payback_descontado())
    print("trc", p.calcular_trc())

    # Análises
    print("\nANÁLISES")
    print("vpl", p.analisar_vpl())
    print("tir", p.analisar_tir())
    print("tirm", p.analisar_tirm())
    print("trc", p.analisar_trc())
    print("payback", p.analisar_payback_simples())
    print("payback_desc", p.analisar_payback_descontado())

    # Análise Completa
    print("\nANÁLISE COMPLETA")
    print(p.analisar_tudo())


def teste_projeto_II():
    """
    Teste de declaração de Projetos II
    Neste teste, crio um projeto P com fluxo bruto vazio e outros atributos explícitos.
    O objetivo deste teste é verificar o funcionamento dos métodos de construção
    e modificação do fluxo de caixa do projeto.
    """

    fluxo = [] # R$
    lcm = 10000 # R$
    tr = 0.10
    tf = 0.10
    tmr = 2 # anos
    tma = 0.10

    p = Projeto(fluxo,lcm,tr,tf,tmr,tma)
    p.adicionar_fluxo_pontual(-100000,0) # Investimento Inicial
    p.adicionar_fluxo_uniforme(20000,5) # Receitas Uniformes
    p.adicionar_fluxo_pontual(50000,5) # Receita Pontual

    print("\nProjeto Original")
    print("Fluxo Bruto:", p.fluxo_bruto)
    print("Fluxo Líquido", p.fluxo_liquido)

    p.adicionar_fluxo_pontual(-5000,7) # Despesa Pontual (extensão do projeto)
    p.adicionar_fluxo_uniforme(-1000,7,3) # Despesas Uniformes

    print("\nProjeto Modificado")
    print("Fluxo Bruto:", p.fluxo_bruto)
    print("Fluxo Líquido", p.fluxo_liquido)


def teste_comparacao_projetos_I():
    """
    Teste de Comparação de Projetos I
    Neste teste, comparo três projetos, A, B e C, pelos métodos VPL, VPLa e TIR.
    """

    # Atributos Globais
    tr = 0.10
    tf = 0.10
    tmr = 2.5 # anos
    tma = 0.20

    # Projeto A
    fluxo_a = [-100000,25000,25000,25000,25000,175000] # R$
    lcm_a = 30000 # R$
    a = Projeto(fluxo_a,lcm_a,tr,tf,tmr)

    # Projeto B
    fluxo_b = [-90000,15000,25000,175000] # R$
    lcm_b = 35000 # R$
    b = Projeto(fluxo_b,lcm_b,tr,tf,tmr)

    # Projeto C
    fluxo_c = [-95000, 10000, 25000, 75000, 50000] # R$
    lcm_c = 20000 # R$
    c = Projeto(fluxo_c,lcm_c,tr,tf,tmr)

    # Projeto A vs Projeto B vs Projeto C
    abc = CompararProjetos(dict(A=a, B=b, C=c), tma)
    
    print("\nFLUXO DE CAIXA LÍQUIDO")
    print(abc.fluxo_liquido())
    
    print("\nVPL")
    print(abc.comparar_vpl(tma))
    print("Melhor:", abc.selecionar_vpl(tma))

    print("\nVPLa")
    print(abc.comparar_vpla(tma))
    print("Melhor:", abc.selecionar_vpla(tma))

    print("\nTIR")
    print(abc.comparar_tir())
    print("Melhor:", abc.selecionar_tir(tma))


def teste_comparacao_projetos_II():
    """
    Teste de Comparação de Projetos II (mais robusto e realista)
    Neste teste de comparação de projetos financeiros, exploro os métodos de construção e modificação do fluxo de caixa.
    Comparo dois projetos de duração diferentes, inicialmente pelo método VPLa, onde o projeto A é superior.
    Em seguida, modifico o projeto A, que era mais curto, para se estender para a mesma duração do projeto B.
    Então, comparo os dois projetos pelo método VPL, que agora é válido, onde o projeto B se mostra muito superior.
    Teste baseado em um Estudo de Caso em que se avalia um "Upgrade" no maquinário de uma empresa.
    """

    tma = 0.05                              # Dado global

    a = Projeto([],0,.1,.1,1)               # Situação atual
    a.adicionar_fluxo_uniforme(5*1000,24)   # Vendas = Lucro/peça * peças produzidas
    a.adicionar_fluxo_pontual(2000,24)      # Sucateio de máquina em fim de vida
    
    b = Projeto([],0,.1,.1,1)               # Projeto "Upgrade"
    b.adicionar_fluxo_pontual(-20000,1)     # Investimento inicial
    b.adicionar_fluxo_uniforme(5*1200,48)   # Vendas = Lucro/peça * peças produzidas
    b.adicionar_fluxo_pontual(2000,48)      # Sucateio de máquina em fim de vida

    ab = CompararProjetos(dict(A=a,B=b))
    
    print(f"\nProjeto A\nn(A)={a.n}\nFluxo Líquido A: {a.fluxo_liquido}")
    print(f"\nProjeto B\nn(B)={b.n}\nFluxo Líquido B: {b.fluxo_liquido}")

    print("\nComparação VPLa")                # Comparação e seleção pelo método VPLa
    print(ab.comparar_vpla(tma))
    print("Melhor: ",ab.selecionar_vpla(tma))
    
    print("\nExtensão do Projeto A para duração do Projeto B")
    a.estender(48)        # Extensão do projeto A, sem novas receitas

    print("\nComparação VPL")                 # Comparação e seleção pelo método VPL
    print(ab.comparar_vpl(tma))
    print("Melhor: ",ab.selecionar_vpl(tma))



def main():

    print("Executando main!")



    # Sucesso!
    print("Main executado com sucesso!")

if __name__ == "__main__":
    main()