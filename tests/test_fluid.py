"""Tests for manywells.pvt.fluid.FluidModel."""

import pytest

from manywells.pvt import (
    R_UNIVERSAL,
    P_REF,
    T_REF,
    density_from_api,
    api_from_density,
    gas_density_from_sg,
    sg_from_gas_density,
)
import dataclasses

import casadi as ca

from manywells.units import M_AIR, CF_PSI, CF_BAR
from manywells.pvt.dead_oil import DeadOil, dead_oil_surface_tension
from manywells.pvt.black_oil import BlackOil
from manywells.pvt.fluid import FluidModel
from manywells.pvt.water import SIGMA_W, water_viscosity

RHO_L = 800.0  # Liquid density at the point (kg/m3); the 'oil' surface tension model does not use it


class TestHelperRoundtrips:
    def test_api_density_roundtrip(self):
        rho = density_from_api(35.0)
        assert api_from_density(rho) == pytest.approx(35.0)

    def test_sg_gas_density_roundtrip(self):
        rho = gas_density_from_sg(0.65)
        assert sg_from_gas_density(rho) == pytest.approx(0.65)

    def test_gas_density_from_sg_methane(self):
        """sg ~0.554 for methane-like gas gives ~0.68 kg/m3."""
        rho = gas_density_from_sg(0.554)
        expected = P_REF * M_AIR * 0.554 / (R_UNIVERSAL * T_REF)
        assert rho == pytest.approx(expected)


class TestFluidModelConstruction:
    def test_default_construction(self):
        fl = FluidModel()
        assert fl.rho_o == 850.0
        assert fl.gor == 200.0
        assert fl.wlr == 0.0
        assert fl.pvt == BlackOil()
        assert fl.pvt.gas_law == 'dak'

    def test_dead_oil_construction(self):
        fl = FluidModel(pvt=DeadOil())
        assert not fl.pvt.dissolves_gas
        assert fl.rs(200.0, 350.0) == 0 and fl.bo(200.0, 350.0) == 1.0

    def test_black_oil_construction(self):
        fl = FluidModel()
        assert fl.pvt.dissolves_gas
        assert float(fl.rs(200.0, 350.0)) > 0

    def test_pvt_must_be_a_pvt_model(self):
        with pytest.raises(ValueError, match='pvt must be a PVTModel'):
            FluidModel(pvt='black_oil')

    def test_densities_come_from_the_pvt_model(self):
        fl = FluidModel(pvt=DeadOil(rho_o=880.0, rho_g=0.9))
        assert (fl.rho_o, fl.rho_g) == (880.0, 0.9)


class TestFluidModelDerivedProperties:
    def test_api_from_rho_o(self):
        fl = FluidModel(pvt=BlackOil(rho_o=850.0))
        assert fl.api == pytest.approx(api_from_density(850.0))

    def test_sg_gas_from_rho_g(self):
        rho_g = gas_density_from_sg(0.65)
        fl = FluidModel(pvt=BlackOil(rho_g=rho_g))
        assert fl.sg_gas == pytest.approx(0.65)

    def test_R_s_from_rho_g(self):
        fl = FluidModel(pvt=BlackOil(rho_g=gas_density_from_sg(0.65)))
        assert fl.R_s == pytest.approx(R_UNIVERSAL / (M_AIR * 0.65))

    def test_M_g_from_rho_g(self):
        fl = FluidModel(pvt=BlackOil(rho_g=gas_density_from_sg(0.65)))
        assert fl.M_g == pytest.approx(M_AIR * 0.65)

    def test_pure_oil_rho_l_equals_rho_o(self):
        fl = FluidModel(pvt=BlackOil(rho_o=850.0), wlr=0.0)
        assert fl.rho_l == pytest.approx(850.0)

    def test_half_wlr_rho_l(self):
        fl = FluidModel(pvt=BlackOil(rho_o=850.0), wlr=0.5)
        expected = 0.5 * fl.rho_w + 0.5 * 850.0
        assert fl.rho_l == pytest.approx(expected)

    def test_half_wlr_cp_l(self):
        fl = FluidModel(wlr=0.5)
        expected = 0.5 * fl.cp_w + 0.5 * fl.cp_o
        assert fl.cp_l == pytest.approx(expected)

    def test_glr_no_water(self):
        fl = FluidModel(gor=200.0, wlr=0.0)
        assert fl.glr == pytest.approx(200.0)

    def test_glr_with_water(self):
        fl = FluidModel(gor=200.0, wlr=0.3)
        assert fl.glr == pytest.approx(200.0 * 0.7)


class TestFluidModelFg:
    def test_f_g_manual_formula_no_water(self):
        fl = FluidModel(pvt=BlackOil(rho_o=850.0, rho_g=gas_density_from_sg(0.65)), gor=200.0, wlr=0.0)
        expected = (fl.rho_g * 200.0) / (fl.rho_g * 200.0 + fl.rho_o)
        assert fl.f_g == pytest.approx(expected)

    def test_f_g_manual_formula_with_water(self):
        fl = FluidModel(pvt=BlackOil(rho_o=850.0, rho_g=gas_density_from_sg(0.65)), gor=200.0, wlr=0.3)
        expected = (fl.rho_g * 200.0) / (fl.rho_g * 200.0 + fl.rho_o + fl.rho_w * 0.3 / 0.7)
        assert fl.f_g == pytest.approx(expected)

    def test_f_g_in_range(self):
        fl = FluidModel()
        assert 0 < fl.f_g < 1

    def test_f_g_zero_gor(self):
        fl = FluidModel(gor=0.0)
        assert fl.f_g == pytest.approx(0.0)


class TestFluidModelFoInLiquid:
    def test_pure_oil(self):
        fl = FluidModel(wlr=0.0)
        assert fl.f_o_in_liquid == pytest.approx(1.0)

    def test_with_water(self):
        fl = FluidModel(wlr=0.3)
        assert 0 < fl.f_o_in_liquid < 1

    def test_near_pure_water(self):
        fl = FluidModel(wlr=0.99)
        assert fl.f_o_in_liquid < 0.02


class TestDeadOilUnifiedInterface:
    def test_rs_returns_zero(self):
        fl = FluidModel(pvt=DeadOil())
        assert fl.rs(100.0, 350.0) == 0

    def test_bo_returns_one(self):
        fl = FluidModel(pvt=DeadOil())
        assert fl.bo(100.0, 350.0) == 1.0

    def test_liquid_density_constant(self):
        fl = FluidModel(pvt=DeadOil(rho_o=850.0), wlr=0.0)
        rho = fl.liquid_density(100.0, 350.0)
        assert rho == pytest.approx(850.0)

    def test_liquid_viscosity_positive(self):
        fl = FluidModel(pvt=DeadOil())
        mu = float(fl.liquid_viscosity(100.0, 273.15 + 60))
        assert mu > 0

    def test_liquid_viscosity_ignores_pressure(self):
        fl = FluidModel(pvt=DeadOil())
        T = 273.15 + 80
        mu_low_p = float(fl.liquid_viscosity(50.0, T))
        mu_high_p = float(fl.liquid_viscosity(300.0, T))
        assert mu_low_p == pytest.approx(mu_high_p)

    def test_surface_tension_positive(self):
        fl = FluidModel(pvt=DeadOil())
        sigma = float(fl.surface_tension(100.0, 273.15 + 60, RHO_L))
        assert sigma > 0

    def test_surface_tension_ignores_pressure(self):
        fl = FluidModel(pvt=DeadOil())
        T = 273.15 + 60
        s1 = float(fl.surface_tension(50.0, T, RHO_L))
        s2 = float(fl.surface_tension(300.0, T, RHO_L))
        assert s1 == pytest.approx(s2)


class TestBlackOilUnifiedInterface:
    @staticmethod
    def _make():
        return FluidModel(
            pvt=BlackOil(
                rho_o=density_from_api(30), rho_g=gas_density_from_sg(0.65), p_sep=200 * CF_PSI / CF_BAR, T_sep=333.15
            ),  # bar
            gor=150.0,
            wlr=0.0,
        )

    def test_rs_positive_at_pressure(self):
        fl = self._make()
        rs = float(fl.rs(150.0, 373.15))
        assert rs > 0

    def test_bo_greater_than_one(self):
        fl = self._make()
        bo = float(fl.bo(150.0, 373.15))
        assert bo > 1.0

    def test_viscosity_less_than_dead(self):
        fl_dead = FluidModel(
            pvt=DeadOil(rho_o=density_from_api(30), rho_g=gas_density_from_sg(0.65)), gor=150.0, wlr=0.0
        )
        fl_live = self._make()
        p, T = 150.0, 273.15 + 80
        mu_dead = float(fl_dead.liquid_viscosity(p, T))
        mu_live = float(fl_live.liquid_viscosity(p, T))
        assert mu_live < mu_dead

    def test_viscosity_positive(self):
        fl = self._make()
        mu = float(fl.liquid_viscosity(200.0, 273.15 + 80))
        assert mu > 0

    def test_surface_tension_less_than_dead(self):
        fl_dead = FluidModel(
            pvt=DeadOil(rho_o=density_from_api(30), rho_g=gas_density_from_sg(0.65)), gor=150.0, wlr=0.0
        )
        fl_live = self._make()
        p, T = 150.0, 273.15 + 80
        sigma_dead = float(fl_dead.surface_tension(p, T, RHO_L))
        sigma_live = float(fl_live.surface_tension(p, T, RHO_L))
        assert sigma_live < sigma_dead

    def test_surface_tension_positive(self):
        fl = self._make()
        sigma = float(fl.surface_tension(200.0, 273.15 + 80, RHO_L))
        assert sigma > 0

    def test_surface_tension_decreases_with_pressure(self):
        fl = self._make()
        T = 273.15 + 80
        sigma_low = float(fl.surface_tension(50.0, T, RHO_L))
        sigma_high = float(fl.surface_tension(250.0, T, RHO_L))
        assert sigma_high < sigma_low


class TestIdealGasZFactor:
    def test_ideal_gas_returns_one(self):
        fl = FluidModel(pvt=BlackOil(gas_law='ideal'))
        assert fl.z_factor(200.0, 350.0) == 1.0

    def test_real_gas_near_one_at_low_pressure(self):
        fl = FluidModel(pvt=BlackOil(rho_g=gas_density_from_sg(0.65)))
        Z = float(fl.z_factor(1.01325, 288.15))
        assert Z == pytest.approx(1.0, abs=0.05)

    def test_real_gas_below_one_at_high_pressure(self):
        fl = FluidModel(pvt=BlackOil(rho_g=gas_density_from_sg(0.65)))
        Z = float(fl.z_factor(200.0, 350.0))
        assert Z < 0.95

    def test_z_factor_positive(self):
        fl = FluidModel(pvt=BlackOil(rho_g=gas_density_from_sg(0.65)))
        for p_bar in [10, 100, 250]:
            Z = float(fl.z_factor(p_bar, 350.0))
            assert Z > 0


class TestGasViscosity:
    def test_positive(self):
        fl = FluidModel()
        mu = float(fl.gas_viscosity(100.0, 273.15 + 60, 50.0))
        assert mu > 0


class TestFrozenAndValidated:
    def test_frozen(self):
        fl = FluidModel()
        with pytest.raises(dataclasses.FrozenInstanceError):
            fl.rho_o = 900.0
        with pytest.raises(dataclasses.FrozenInstanceError):
            fl.rho_l_typo = 900.0  # an assignment to a field that does not exist fails too

    def test_invalid_gas_law(self):
        with pytest.raises(ValueError, match='gas_law'):
            FluidModel(pvt=BlackOil(gas_law='standing-katz'))

    def test_invalid_surface_tension_model(self):
        with pytest.raises(ValueError, match='surface_tension_model'):
            FluidModel(surface_tension_model='water')

    def test_invalid_wlr(self):
        with pytest.raises(ValueError, match='Water-liquid ratio'):
            FluidModel(wlr=1.0)

    @pytest.mark.parametrize(
        'field, make',
        [
            ('p_bubble', lambda: BlackOil(p_bubble=-10.0)),  # gave NaN rows
            ('gor', lambda: FluidModel(gor=-50.0)),  # gave a negative gas rate
            ('rho_o', lambda: DeadOil(rho_o=-800.0)),  # gave a negative liquid density
            ('rho_g', lambda: DeadOil(rho_g=-0.8)),
            ('rho_o', lambda: BlackOil(rho_o=float('nan'))),
            ('rho_w', lambda: FluidModel(rho_w=0.0, wlr=0.5)),
            ('cp_g', lambda: FluidModel(cp_g=-1.0)),
            ('p_sep', lambda: BlackOil(p_sep=0.0)),  # gave a bare 'math domain error'
            ('T_sep', lambda: BlackOil(T_sep=float('inf'))),
            ('gor', lambda: FluidModel(gor=float('nan'))),
            ('sigma_w', lambda: FluidModel(sigma_w=0.0)),
            ('sigma_w', lambda: FluidModel(sigma_w=float('inf'))),
        ],
    )
    def test_non_physical_inputs(self, field, make):
        with pytest.raises(ValueError, match=field):
            make()


class TestSurfaceTensionModels:
    def test_liquid_model_uses_the_local_liquid_density(self):
        """'liquid' is v1.0.0's: the dead-oil correlation at the state's rho_l (PVT-MIX-5)."""
        fl = FluidModel(pvt=DeadOil(), surface_tension_model='liquid')
        T = 330.0
        for rho_l in (750.0, 850.0, 950.0):
            assert float(fl.surface_tension(100.0, T, rho_l)) == float(dead_oil_surface_tension(rho_l, T))

    def test_oil_model_ignores_the_local_liquid_density(self):
        fl = FluidModel(pvt=DeadOil(), surface_tension_model='oil')
        T = 330.0
        assert float(fl.surface_tension(100.0, T, 750.0)) == float(dead_oil_surface_tension(fl.rho_o, T))
        assert float(fl.surface_tension(100.0, T, 950.0)) == float(dead_oil_surface_tension(fl.rho_o, T))


class TestMixedSurfaceTension:
    """PVT-MIX-11: the gas-oil tension of PVT-MIX-7 and the gas-water tension of PVT-WAT-4, weighted by the in-situ
    water fraction of the liquid (specs/features/023-water-surface-tension.md)."""

    PVT = BlackOil(rho_o=density_from_api(35), rho_g=gas_density_from_sg(0.65))
    POINTS = ((20.0, 300.0), (100.0, 350.0), (250.0, 400.0))

    def fluids(self, wlr, pvt=None, **kw):
        pvt = pvt or self.PVT
        return (
            FluidModel(pvt=pvt, gor=150.0, wlr=wlr, **kw),
            FluidModel(pvt=pvt, gor=150.0, wlr=wlr, surface_tension_model='oil'),
        )

    def test_is_the_default_with_its_gas_water_tension(self):
        fl = FluidModel()
        assert fl.surface_tension_model == 'mixed' and fl.sigma_w == SIGMA_W == 0.055

    def test_without_water_it_is_the_oil_model_exactly(self):
        mixed, oil = self.fluids(0.0)
        for p, T in self.POINTS:
            assert float(mixed.surface_tension(p, T, 800.0)) == float(oil.surface_tension(p, T, 800.0))

    def test_with_dead_oil_the_weight_is_the_water_liquid_ratio(self):
        for wlr in (0.2, 0.7):
            mixed, oil = self.fluids(wlr, pvt=DeadOil())
            for p, T in self.POINTS:
                sigma_o = float(oil.surface_tension(p, T, 0.0))
                expected = wlr * SIGMA_W + (1 - wlr) * sigma_o
                assert float(mixed.surface_tension(p, T, 0.0)) == pytest.approx(expected, rel=1e-14)

    def test_the_weight_is_the_in_situ_water_fraction(self):
        """Below the water-liquid ratio where the oil swells, the weight of the viscosity (PVT-MIX-8)."""
        mixed, oil = self.fluids(0.5)
        p, T = 250.0, 380.0
        lambda_w = mixed.wlr / float(mixed.liquid_fvf(p, T))
        assert lambda_w < mixed.wlr
        sigma_o = float(oil.surface_tension(p, T, 0.0))
        expected = lambda_w * SIGMA_W + (1 - lambda_w) * sigma_o
        assert float(mixed.surface_tension(p, T, 0.0)) == pytest.approx(expected, rel=1e-14)

    def test_rises_with_water_towards_the_gas_water_tension(self):
        for p, T in self.POINTS:
            sigmas = [float(self.fluids(wlr)[0].surface_tension(p, T, 0.0)) for wlr in (0.0, 0.3, 0.6, 0.9, 0.999)]
            assert sigmas[0] < SIGMA_W
            assert all(a < b for a, b in zip(sigmas, sigmas[1:]))
            assert sigmas[-1] == pytest.approx(SIGMA_W, rel=2e-3)

    def test_takes_the_fluids_gas_water_tension(self):
        lo, _ = self.fluids(0.6, sigma_w=0.04)
        hi, _ = self.fluids(0.6, sigma_w=0.07)
        assert float(lo.surface_tension(100.0, 350.0, 0.0)) < float(hi.surface_tension(100.0, 350.0, 0.0))

    def test_symbolic_equals_float(self):
        mixed, _ = self.fluids(0.5)
        p, T = ca.SX.sym('p'), ca.SX.sym('T')
        f = ca.Function('sigma', [p, T], [mixed.surface_tension(p, T, 0.0)])
        for pv, Tv in self.POINTS:
            assert float(f(pv, Tv)) == pytest.approx(float(mixed.surface_tension(pv, Tv, 0.0)), rel=1e-14)


class TestPhaseRates:
    def test_reservoir_gas_rate(self):
        fl = FluidModel()
        assert fl.reservoir_gas_rate(10.0) == pytest.approx(10.0 * fl.f_g / (1 - fl.f_g))

    def test_dead_oil_rates_are_exact_and_independent_of_p_and_T(self):
        """Dead oil has no mass transfer (BAL-3): the rates are the reservoir's plus the lift gas, exactly."""
        fl = FluidModel(pvt=DeadOil())
        w_res, w_lg = 12.0, 0.7
        for p, T in ((20.0, 290.0), (300.0, 400.0)):
            w_g, w_l = fl.phase_rates(p, T, w_res, w_lg)
            assert w_g == fl.reservoir_gas_rate(w_res) + w_lg
            assert w_l == w_res

    def test_black_oil_conserves_mass_and_dissolves_gas(self):
        fl = FluidModel()
        w_res, w_lg = 12.0, 0.7
        total = fl.reservoir_gas_rate(w_res) + w_lg + w_res
        w_g_lo, w_l_lo = (float(v) for v in fl.phase_rates(50.0, 350.0, w_res, w_lg))
        w_g_hi, w_l_hi = (float(v) for v in fl.phase_rates(250.0, 350.0, w_res, w_lg))
        assert w_g_lo + w_l_lo == pytest.approx(total, rel=1e-6)
        assert w_g_hi + w_l_hi == pytest.approx(total, rel=1e-6)
        assert w_l_hi > w_l_lo > w_res  # more gas dissolves at higher pressure


class TestLiquidVolume:
    """PVT-MIX-6 and PVT-MIX-8: oil and water mixed by their volumes at (p, T), with the water incompressible."""

    POINTS = ((100.0, 350.0), (250.0, 380.0), (180.0, 400.0))  # (p, T) where R_so is below the gas-oil ratio

    @staticmethod
    def _fluid(wlr, pvt=BlackOil):
        return FluidModel(pvt=pvt(rho_o=density_from_api(35.0), rho_g=gas_density_from_sg(0.65)), gor=150.0, wlr=wlr)

    @pytest.mark.parametrize('wlr', (0.0, 0.2, 0.5, 0.8))
    def test_liquid_volume_rate_is_the_in_situ_volume_rate(self, wlr):
        """w_l / rho_l is the oil and water's volume rate at (p, T), Q_l,sc ((1 - wlr) B_o + wlr B_w) with B_w = 1,
        where PVT-OIL-13 dissolves R_so in full, up to its smoothing."""
        fl = self._fluid(wlr)
        w_res = 20.0
        for p, T in self.POINTS:
            assert float(fl.rs(p, T)) < 0.8 * fl.gor
            _, w_l = fl.phase_rates(p, T, w_res, 0.0)
            q_sc = w_res / fl.rho_l  # Stock-tank liquid volume rate (Sm3/s)
            in_situ = q_sc * ((1 - wlr) * float(fl.bo(p, T)) + wlr)
            assert float(w_l) / float(fl.liquid_density(p, T)) == pytest.approx(in_situ, rel=1e-6)

    @pytest.mark.parametrize('wlr', (0.1, 0.4, 0.8))
    def test_dead_oil_is_the_constant_exactly(self, wlr):
        """With dead oil B_l = 1, and the density is the liquid's at standard conditions, bit for bit (PVT-MIX-1)."""
        fl = self._fluid(wlr, DeadOil)
        for p, T in self.POINTS:
            assert fl.liquid_fvf(p, T) == 1.0
            assert fl.liquid_density(p, T) == fl.rho_l

    @pytest.mark.parametrize('wlr', (0.2, 0.5, 0.8))
    def test_density_lies_between_live_oil_and_water(self, wlr):
        """The in-situ mix is lighter than the mix by the water fraction at standard conditions, as the oil swells."""
        fl, oil = self._fluid(wlr), self._fluid(0.0)
        for p, T in self.POINTS:
            rho_lo, rho_l = float(oil.liquid_density(p, T)), float(fl.liquid_density(p, T))
            assert rho_lo < rho_l < fl.rho_w
            assert rho_l < wlr * fl.rho_w + (1 - wlr) * rho_lo

    def test_viscosity_weights_water_by_its_in_situ_fraction(self):
        p, T = 250.0, 380.0
        mu_w = float(water_viscosity(T))
        mu_o = float(self._fluid(0.0).liquid_viscosity(p, T))
        for wlr in (0.2, 0.5, 0.8):
            fl = self._fluid(wlr)
            lambda_w = wlr / float(fl.liquid_fvf(p, T))
            assert lambda_w < wlr
            assert float(fl.liquid_viscosity(p, T)) == pytest.approx(lambda_w * mu_w + (1 - lambda_w) * mu_o, rel=1e-12)
        mu_od = float(self._fluid(0.0, DeadOil).liquid_viscosity(p, T))
        mu_l = float(self._fluid(0.5, DeadOil).liquid_viscosity(p, T))
        assert mu_l == pytest.approx(0.5 * mu_w + 0.5 * mu_od, rel=1e-12)  # dead oil: by the water-liquid ratio


class TestGasOilRatioCap:
    """PVT-OIL-15: the oil holds no more dissolved gas than the stream carries (issue #16), and PVT-OIL-13 dissolves
    the reservoir gas in full where the oil is undersaturated."""

    P, T, GOR = 250.0, 360.0, 50.0  # Vazquez-Beggs gives 95 Sm3/Sm3 here: undersaturated

    @staticmethod
    def _fluid(gor, wlr=0.0):
        return FluidModel(pvt=BlackOil(rho_o=850.0), gor=gor, wlr=wlr)

    def test_rs_is_capped_at_the_gas_oil_ratio(self):
        fl = self._fluid(self.GOR)
        assert float(fl.pvt.rs(self.P, self.T)) > 90.0  # the correlation, uncapped
        assert float(fl.rs(self.P, self.T)) == pytest.approx(self.GOR, abs=1e-6)
        assert float(fl.bo(self.P, self.T)) == pytest.approx(float(fl.bo(400.0, self.T)), rel=1e-9)
        assert float(fl.rs(30.0, self.T)) == pytest.approx(float(fl.pvt.rs(30.0, self.T)), rel=1e-9)  # saturated

    def test_density_is_the_oil_with_the_gas_it_carries(self):
        """Issue #16's example: 716.3 kg/m3, where R_so(p, T) uncapped gave 674.8."""
        fl = self._fluid(self.GOR)
        assert float(fl.liquid_density(self.P, self.T)) == pytest.approx(716.3, abs=0.05)
        assert float(fl.liquid_density(self.P, self.T)) == pytest.approx(
            float(fl.liquid_density(400.0, self.T)), rel=1e-9
        )  # no more gas dissolves above the bubble point

    def test_viscosity_and_surface_tension_follow_the_cap(self):
        """PVT-OIL-11 and PVT-OIL-12 see the gas dissolved, not the gas the oil could dissolve."""
        capped, saturated = self._fluid(self.GOR), self._fluid(200.0)
        assert float(saturated.rs(self.P, self.T)) > 90.0
        for f in ('oil_viscosity', 'oil_surface_tension'):
            at_cap = float(getattr(capped._hc, f)(self.P, self.T))
            assert at_cap == pytest.approx(float(getattr(capped._hc, f)(400.0, self.T)), rel=1e-9)
            assert at_cap > float(getattr(saturated._hc, f)(self.P, self.T))  # less gas: more viscous, higher tension

    @pytest.mark.parametrize('wlr', (0.0, 0.4))
    def test_undersaturated_oil_dissolves_all_reservoir_gas(self, wlr):
        """PVT-OIL-13 dissolves the reservoir gas in full, up to a smoothing in proportion to the rate, and the
        liquid's volume rate is the in-situ one (PVT-MIX-6)."""
        fl = self._fluid(self.GOR, wlr)
        for w_res in (0.5, 20.0):
            w_g_res = fl.reservoir_gas_rate(w_res)
            w_g, w_l = (float(v) for v in fl.phase_rates(self.P, self.T, w_res, 0.0))
            assert 0 <= w_g_res - (w_l - w_res) < 1e-5 * w_g_res  # 8e-4 of 281 scf/STB
            assert w_g == pytest.approx(5e-4, rel=1e-2)  # SMO-1's floor on the free gas
            in_situ = w_res / fl.rho_l * float(fl.liquid_fvf(self.P, self.T))
            assert w_l / float(fl.liquid_density(self.P, self.T)) == pytest.approx(in_situ, rel=1e-6)

    def test_no_dissolved_gas_without_flow(self):
        w_g, w_l = (float(v) for v in self._fluid(self.GOR).phase_rates(self.P, self.T, 0.0, 1.0))
        assert w_l == 0.0 and w_g == pytest.approx(1.0, rel=1e-6)


class TestPressuresInBar:
    def test_bubble_point_in_bar_caps_rs(self):
        fl = FluidModel(pvt=BlackOil(p_bubble=150.0))
        T = 360.0
        assert float(fl.rs(250.0, T)) == pytest.approx(float(fl.rs(150.0, T)), rel=1e-3)
        assert float(fl.rs(100.0, T)) < float(fl.rs(150.0, T))

    def test_default_separator_pressure_is_standard_pressure(self):
        assert FluidModel().pvt.p_sep == pytest.approx(P_REF / CF_BAR)
