import Baseline
import CorinthiansFirst01
import Matthew1417Draft01
import MatthewHealing01
import MatthewResponses02
import RecoveredJON
import RecoveredOBA
import Romans01
import CBAKernel.Bridge

namespace CBA.Kernel.Bridges.Sample0001
open CBA.Framework CBA.Kernel

def raw_C_M5_A44A_dab4e2ea8d : RFormula :=
  (.all "a" .person (.all "b" .person (.imp (.atom "legacy.AdversaryInterpretation.addressed" [.var "a"]) (.imp (.atom "legacy.AdversaryInterpretation.enemy" [.var "a", .var "b"]) (.atom "legacy.AdversaryInterpretation.prescribedLove" [.var "a", .var "b"])))))
def sig_C_M5_A44A_dab4e2ea8d : Sig := ⟨[("legacy.AdversaryInterpretation.addressed", [.person]), ("legacy.AdversaryInterpretation.enemy", [.person, .person]), ("legacy.AdversaryInterpretation.prescribedLove", [.person, .person])], []⟩
theorem validated_C_M5_A44A_dab4e2ea8d (D : Domain) (I : Interpretation D) :
    Validated I (CBA.Generated.Baseline.under_C_M5_A44A_dab4e2ea8d D I) "M5.A44A" sig_C_M5_A44A_dab4e2ea8d raw_C_M5_A44A_dab4e2ea8d :=
  ⟨rfl, _, rfl, Iff.rfl⟩

def raw_C_CANON_JON_3_4_warning_9c2cfc2252 : RFormula :=
  (.atom "cba.jon.v1.reported_city_overturn_warning" [.const "canon.JON.narrative", .const "canon.JON.Jonah", .const "canon.JON.Nineveh", .const "canon.JON.fortyDays"])
def sig_C_CANON_JON_3_4_warning_9c2cfc2252 : Sig := ⟨[("cba.jon.v1.reported_city_overturn_warning", [.context, .person, .place, .quantity])], [("canon.JON.narrative", .context), ("canon.JON.Jonah", .person), ("canon.JON.Nineveh", .place), ("canon.JON.fortyDays", .quantity)]⟩
theorem validated_C_CANON_JON_3_4_warning_9c2cfc2252 (D : Domain) (I : Interpretation D) :
    Validated I (CBA.Generated.RecoveredJON.under_C_CANON_JON_3_4_warning_9c2cfc2252 D I) "CANON.JON.3.4.warning" sig_C_CANON_JON_3_4_warning_9c2cfc2252 raw_C_CANON_JON_3_4_warning_9c2cfc2252 :=
  ⟨rfl, _, rfl, Iff.rfl⟩

def raw_C_CANON_JON_3_10_relent_4346b305b1 : RFormula :=
  (.atom "cba.jon.v1.narrated_divine_relents_disaster" [.const "canon.JON.narrative", .const "canon.JON.LORD", .const "canon.JON.Nineveh"])
def sig_C_CANON_JON_3_10_relent_4346b305b1 : Sig := ⟨[("cba.jon.v1.narrated_divine_relents_disaster", [.context, .divineReferent, .place])], [("canon.JON.narrative", .context), ("canon.JON.LORD", .divineReferent), ("canon.JON.Nineveh", .place)]⟩
theorem validated_C_CANON_JON_3_10_relent_4346b305b1 (D : Domain) (I : Interpretation D) :
    Validated I (CBA.Generated.RecoveredJON.under_C_CANON_JON_3_10_relent_4346b305b1 D I) "CANON.JON.3.10.relent" sig_C_CANON_JON_3_10_relent_4346b305b1 raw_C_CANON_JON_3_10_relent_4346b305b1 :=
  ⟨rfl, _, rfl, Iff.rfl⟩

def raw_C_CANON_OBA_04_broughtDown_e9751ecb2a : RFormula :=
  (.imp (.atom "cba.oba.v1.imagined_exaltation_case" [.const "canon.OBA.oracle", .const "canon.OBA.Edom", .const "canon.OBA.eagleStarsExaltation"]) (.and (.atom "cba.oba.v1.predicts_event" [.const "canon.OBA.oracle", .const "canon.OBA.event.04.broughtDown", .const "canon.OBA.oracleHorizon"]) (.and (.atom "cba.oba.v1.content_action" [.const "canon.OBA.oracle", .const "canon.OBA.event.04.broughtDown", .const "canon.OBA.action.bringDown"]) (.and (.atom "cba.oba.v1.content_divine_actor" [.const "canon.OBA.oracle", .const "canon.OBA.event.04.broughtDown", .const "canon.OBA.LORD"]) (.atom "cba.oba.v1.content_group_patient" [.const "canon.OBA.oracle", .const "canon.OBA.event.04.broughtDown", .const "canon.OBA.Edom"])))))
def sig_C_CANON_OBA_04_broughtDown_e9751ecb2a : Sig := ⟨[("cba.oba.v1.imagined_exaltation_case", [.context, .group, .disposition]), ("cba.oba.v1.predicts_event", [.context, .event, .time]), ("cba.oba.v1.content_action", [.context, .event, .action]), ("cba.oba.v1.content_divine_actor", [.context, .event, .divineReferent]), ("cba.oba.v1.content_group_patient", [.context, .event, .group])], [("canon.OBA.oracle", .context), ("canon.OBA.Edom", .group), ("canon.OBA.eagleStarsExaltation", .disposition), ("canon.OBA.event.04.broughtDown", .event), ("canon.OBA.oracleHorizon", .time), ("canon.OBA.action.bringDown", .action), ("canon.OBA.LORD", .divineReferent)]⟩
theorem validated_C_CANON_OBA_04_broughtDown_e9751ecb2a (D : Domain) (I : Interpretation D) :
    Validated I (CBA.Generated.RecoveredOBA.under_C_CANON_OBA_04_broughtDown_e9751ecb2a D I) "CANON.OBA.04.broughtDown" sig_C_CANON_OBA_04_broughtDown_e9751ecb2a raw_C_CANON_OBA_04_broughtDown_e9751ecb2a :=
  ⟨rfl, _, rfl, Iff.rfl⟩

def raw_C_CBA_Romans01_14_preferAbstain_d8bf0e16a7 : RFormula :=
  (.all "x" .person (.all "y" .person (.all "a" .action (.imp (.and (.and (.atom "cba.rel.v1.person_addressed" [.const "CBA.Romans01.ROM", .var "x"]) (.atom "CBA.Romans01.brotherInDispute" [.const "CBA.Romans01.ROM", .var "x", .var "y"])) (.atom "CBA.Romans01.wouldCauseBrotherToStumble" [.const "CBA.Romans01.ROM", .var "x", .var "y", .var "a"])) (.atom "CBA.Romans01.abstentionPreferableForBrother" [.const "CBA.Romans01.ROM", .var "x", .var "y", .var "a"])))))
def sig_C_CBA_Romans01_14_preferAbstain_d8bf0e16a7 : Sig := ⟨[("cba.rel.v1.person_addressed", [.context, .person]), ("CBA.Romans01.brotherInDispute", [.context, .person, .person]), ("CBA.Romans01.wouldCauseBrotherToStumble", [.context, .person, .person, .action]), ("CBA.Romans01.abstentionPreferableForBrother", [.context, .person, .person, .action])], [("CBA.Romans01.ROM", .context)]⟩
theorem validated_C_CBA_Romans01_14_preferAbstain_d8bf0e16a7 (D : Domain) (I : Interpretation D) :
    Validated I (CBA.Generated.Romans01.under_C_CBA_Romans01_14_preferAbstain_d8bf0e16a7 D I) "CBA.Romans01.14.preferAbstain" sig_C_CBA_Romans01_14_preferAbstain_d8bf0e16a7 raw_C_CBA_Romans01_14_preferAbstain_d8bf0e16a7 :=
  ⟨rfl, _, rfl, Iff.rfl⟩

def raw_C_CBA_CorinthiansFirst01_15_resurrectionConditional_0c40b13030 : RFormula :=
  (.imp (.not (.atom "CBA.CorinthiansFirst01.resurrectionOfDeadInArgument" [.const "CBA.CorinthiansFirst01.1CO"])) (.not (.atom "CBA.CorinthiansFirst01.ChristRaisedInArgument" [.const "CBA.CorinthiansFirst01.1CO", .const "CBA.CorinthiansFirst01.divineReferent.Christ"])))
def sig_C_CBA_CorinthiansFirst01_15_resurrectionConditional_0c40b13030 : Sig := ⟨[("CBA.CorinthiansFirst01.resurrectionOfDeadInArgument", [.context]), ("CBA.CorinthiansFirst01.ChristRaisedInArgument", [.context, .divineReferent])], [("CBA.CorinthiansFirst01.1CO", .context), ("CBA.CorinthiansFirst01.divineReferent.Christ", .divineReferent)]⟩
theorem validated_C_CBA_CorinthiansFirst01_15_resurrectionConditional_0c40b13030 (D : Domain) (I : Interpretation D) :
    Validated I (CBA.Generated.CorinthiansFirst01.under_C_CBA_CorinthiansFirst01_15_resurrectionConditional_0c40b13030 D I) "CBA.CorinthiansFirst01.15.resurrectionConditional" sig_C_CBA_CorinthiansFirst01_15_resurrectionConditional_0c40b13030 raw_C_CBA_CorinthiansFirst01_15_resurrectionConditional_0c40b13030 :=
  ⟨rfl, _, rfl, Iff.rfl⟩

def raw_C_CBA_CorinthiansFirst01_15_worthlessConditional_9473384fb6 : RFormula :=
  (.imp (.not (.atom "CBA.CorinthiansFirst01.ChristRaisedInArgument" [.const "CBA.CorinthiansFirst01.1CO", .const "CBA.CorinthiansFirst01.divineReferent.Christ"])) (.and (.atom "CBA.CorinthiansFirst01.preachingWorthlessInArgument" [.const "CBA.CorinthiansFirst01.1CO", .const "CBA.CorinthiansFirst01.group.Paul_and_associates"]) (.atom "CBA.CorinthiansFirst01.faithWorthlessInArgument" [.const "CBA.CorinthiansFirst01.1CO", .const "CBA.CorinthiansFirst01.group.Corinthian_addressees"])))
def sig_C_CBA_CorinthiansFirst01_15_worthlessConditional_9473384fb6 : Sig := ⟨[("CBA.CorinthiansFirst01.ChristRaisedInArgument", [.context, .divineReferent]), ("CBA.CorinthiansFirst01.preachingWorthlessInArgument", [.context, .group]), ("CBA.CorinthiansFirst01.faithWorthlessInArgument", [.context, .group])], [("CBA.CorinthiansFirst01.1CO", .context), ("CBA.CorinthiansFirst01.divineReferent.Christ", .divineReferent), ("CBA.CorinthiansFirst01.group.Paul_and_associates", .group), ("CBA.CorinthiansFirst01.group.Corinthian_addressees", .group)]⟩
theorem validated_C_CBA_CorinthiansFirst01_15_worthlessConditional_9473384fb6 (D : Domain) (I : Interpretation D) :
    Validated I (CBA.Generated.CorinthiansFirst01.under_C_CBA_CorinthiansFirst01_15_worthlessConditional_9473384fb6 D I) "CBA.CorinthiansFirst01.15.worthlessConditional" sig_C_CBA_CorinthiansFirst01_15_worthlessConditional_9473384fb6 raw_C_CBA_CorinthiansFirst01_15_worthlessConditional_9473384fb6 :=
  ⟨rfl, _, rfl, Iff.rfl⟩

def raw_C_CBA_CorinthiansFirst01_15_futilityConditional_ce30804965 : RFormula :=
  (.imp (.not (.atom "CBA.CorinthiansFirst01.ChristRaisedInArgument" [.const "CBA.CorinthiansFirst01.1CO", .const "CBA.CorinthiansFirst01.divineReferent.Christ"])) (.and (.atom "CBA.CorinthiansFirst01.faithFutileInArgument" [.const "CBA.CorinthiansFirst01.1CO", .const "CBA.CorinthiansFirst01.group.Corinthian_addressees"]) (.atom "CBA.CorinthiansFirst01.stillInSinsInArgument" [.const "CBA.CorinthiansFirst01.1CO", .const "CBA.CorinthiansFirst01.group.Corinthian_addressees"])))
def sig_C_CBA_CorinthiansFirst01_15_futilityConditional_ce30804965 : Sig := ⟨[("CBA.CorinthiansFirst01.ChristRaisedInArgument", [.context, .divineReferent]), ("CBA.CorinthiansFirst01.faithFutileInArgument", [.context, .group]), ("CBA.CorinthiansFirst01.stillInSinsInArgument", [.context, .group])], [("CBA.CorinthiansFirst01.1CO", .context), ("CBA.CorinthiansFirst01.divineReferent.Christ", .divineReferent), ("CBA.CorinthiansFirst01.group.Corinthian_addressees", .group)]⟩
theorem validated_C_CBA_CorinthiansFirst01_15_futilityConditional_ce30804965 (D : Domain) (I : Interpretation D) :
    Validated I (CBA.Generated.CorinthiansFirst01.under_C_CBA_CorinthiansFirst01_15_futilityConditional_ce30804965 D I) "CBA.CorinthiansFirst01.15.futilityConditional" sig_C_CBA_CorinthiansFirst01_15_futilityConditional_ce30804965 raw_C_CBA_CorinthiansFirst01_15_futilityConditional_ce30804965 :=
  ⟨rfl, _, rfl, Iff.rfl⟩

def raw_C_R21_MAT_8_2_request_692ae1758f : RFormula :=
  (.and (.atom "CBA.GospelR21.action_target" [.const "R21.Matthew", .const "R21.action.cleanseLeper", .const "R21.MAT.8.leper"]) (.imp (.atom "CBA.GospelR21.content_willing" [.const "R21.MAT8.leperSpeech", .const "R21.MAT.Jesus", .const "R21.action.cleanseLeper"]) (.atom "CBA.GospelR21.content_capable" [.const "R21.MAT8.leperSpeech", .const "R21.MAT.Jesus", .const "R21.action.cleanseLeper"])))
def sig_C_R21_MAT_8_2_request_692ae1758f : Sig := ⟨[("CBA.GospelR21.action_target", [.context, .action, .person]), ("CBA.GospelR21.content_willing", [.context, .person, .action]), ("CBA.GospelR21.content_capable", [.context, .person, .action])], [("R21.Matthew", .context), ("R21.action.cleanseLeper", .action), ("R21.MAT.8.leper", .person), ("R21.MAT8.leperSpeech", .context), ("R21.MAT.Jesus", .person)]⟩
theorem validated_C_R21_MAT_8_2_request_692ae1758f (D : Domain) (I : Interpretation D) :
    Validated I (CBA.Generated.MatthewHealing01.under_C_R21_MAT_8_2_request_692ae1758f D I) "R21.MAT.8.2.request" sig_C_R21_MAT_8_2_request_692ae1758f raw_C_R21_MAT_8_2_request_692ae1758f :=
  ⟨rfl, _, rfl, Iff.rfl⟩

def raw_C_R21_MAT_8_3_willing_dd6dad1abc : RFormula :=
  (.and (.atom "CBA.GospelR21.reported_willing" [.const "R21.Matthew", .const "R21.MAT.Jesus", .const "R21.action.cleanseLeper"]) (.atom "CBA.GospelR21.action_target" [.const "R21.Matthew", .const "R21.action.cleanseLeper", .const "R21.MAT.8.leper"]))
def sig_C_R21_MAT_8_3_willing_dd6dad1abc : Sig := ⟨[("CBA.GospelR21.reported_willing", [.context, .person, .action]), ("CBA.GospelR21.action_target", [.context, .action, .person])], [("R21.Matthew", .context), ("R21.MAT.Jesus", .person), ("R21.action.cleanseLeper", .action), ("R21.MAT.8.leper", .person)]⟩
theorem validated_C_R21_MAT_8_3_willing_dd6dad1abc (D : Domain) (I : Interpretation D) :
    Validated I (CBA.Generated.MatthewHealing01.under_C_R21_MAT_8_3_willing_dd6dad1abc D I) "R21.MAT.8.3.willing" sig_C_R21_MAT_8_3_willing_dd6dad1abc raw_C_R21_MAT_8_3_willing_dd6dad1abc :=
  ⟨rfl, _, rfl, Iff.rfl⟩

def raw_C_R21_MAT_8_28_twoMen_d61a31fee3 : RFormula :=
  (.and (.and (.atom "CBA.GospelR21.narrated_performed" [.const "R21.Matthew", .const "R21.MAT.8.possessed1", .const "R21.action.meetJesus", .const "R21.event.8.28.meet1"]) (.atom "CBA.GospelR21.event_patient" [.const "R21.Matthew", .const "R21.event.8.28.meet1", .const "R21.MAT.Jesus"])) (.and (.and (.atom "CBA.GospelR21.narrated_performed" [.const "R21.Matthew", .const "R21.MAT.8.possessed2", .const "R21.action.meetJesus", .const "R21.event.8.28.meet2"]) (.atom "CBA.GospelR21.event_patient" [.const "R21.Matthew", .const "R21.event.8.28.meet2", .const "R21.MAT.Jesus"])) (.not (.eq (.const "R21.MAT.8.possessed1") (.const "R21.MAT.8.possessed2")))))
def sig_C_R21_MAT_8_28_twoMen_d61a31fee3 : Sig := ⟨[("CBA.GospelR21.narrated_performed", [.context, .person, .action, .event]), ("CBA.GospelR21.event_patient", [.context, .event, .person])], [("R21.Matthew", .context), ("R21.MAT.8.possessed1", .person), ("R21.action.meetJesus", .action), ("R21.event.8.28.meet1", .event), ("R21.MAT.Jesus", .person), ("R21.MAT.8.possessed2", .person), ("R21.event.8.28.meet2", .event)]⟩
theorem validated_C_R21_MAT_8_28_twoMen_d61a31fee3 (D : Domain) (I : Interpretation D) :
    Validated I (CBA.Generated.MatthewResponses02.under_C_R21_MAT_8_28_twoMen_d61a31fee3 D I) "R21.MAT.8.28.twoMen" sig_C_R21_MAT_8_28_twoMen_d61a31fee3 raw_C_R21_MAT_8_28_twoMen_d61a31fee3 :=
  ⟨rfl, _, rfl, Iff.rfl⟩

def raw_C_R21_MAT_9_34_accusation_ae5e774d3a : RFormula :=
  (.atom "CBA.GospelR21.attributed_accusation" [.const "R21.Matthew", .const "R21.MAT.9.Pharisees", .const "R21.MAT.Jesus", .const "R21.action.expelThroughDemonPrince"])
def sig_C_R21_MAT_9_34_accusation_ae5e774d3a : Sig := ⟨[("CBA.GospelR21.attributed_accusation", [.context, .group, .person, .action])], [("R21.Matthew", .context), ("R21.MAT.9.Pharisees", .group), ("R21.MAT.Jesus", .person), ("R21.action.expelThroughDemonPrince", .action)]⟩
theorem validated_C_R21_MAT_9_34_accusation_ae5e774d3a (D : Domain) (I : Interpretation D) :
    Validated I (CBA.Generated.MatthewResponses02.under_C_R21_MAT_9_34_accusation_ae5e774d3a D I) "R21.MAT.9.34.accusation" sig_C_R21_MAT_9_34_accusation_ae5e774d3a raw_C_R21_MAT_9_34_accusation_ae5e774d3a :=
  ⟨rfl, _, rfl, Iff.rfl⟩

def raw_C_CBA_GospelContinuation1417_14_satisfaction_ed15243aed : RFormula :=
  (.atom "CBA.GospelContinuation1417.narratedGroupAteAndSatisfied" [.const "CBA.GospelContinuation1417.context14Feeding", .const "CBA.GospelContinuation1417.crowd14", .const "CBA.GospelContinuation1417.provisions14", .const "CBA.GospelContinuation1417.event.feeding14"])
def sig_C_CBA_GospelContinuation1417_14_satisfaction_ed15243aed : Sig := ⟨[("CBA.GospelContinuation1417.narratedGroupAteAndSatisfied", [.context, .group, .object, .event])], [("CBA.GospelContinuation1417.context14Feeding", .context), ("CBA.GospelContinuation1417.crowd14", .group), ("CBA.GospelContinuation1417.provisions14", .object), ("CBA.GospelContinuation1417.event.feeding14", .event)]⟩
theorem validated_C_CBA_GospelContinuation1417_14_satisfaction_ed15243aed (D : Domain) (I : Interpretation D) :
    Validated I (CBA.Generated.Matthew1417Draft01.under_C_CBA_GospelContinuation1417_14_satisfaction_ed15243aed D I) "CBA.GospelContinuation1417.14.satisfaction" sig_C_CBA_GospelContinuation1417_14_satisfaction_ed15243aed raw_C_CBA_GospelContinuation1417_14_satisfaction_ed15243aed :=
  ⟨rfl, _, rfl, Iff.rfl⟩

def raw_C_CBA_GospelContinuation1417_15_satisfaction_8d84e679ae : RFormula :=
  (.atom "CBA.GospelContinuation1417.narratedGroupAteAndSatisfied" [.const "CBA.GospelContinuation1417.context15Feeding", .const "CBA.GospelContinuation1417.crowd15", .const "CBA.GospelContinuation1417.provisions15", .const "CBA.GospelContinuation1417.event.feeding15"])
def sig_C_CBA_GospelContinuation1417_15_satisfaction_8d84e679ae : Sig := ⟨[("CBA.GospelContinuation1417.narratedGroupAteAndSatisfied", [.context, .group, .object, .event])], [("CBA.GospelContinuation1417.context15Feeding", .context), ("CBA.GospelContinuation1417.crowd15", .group), ("CBA.GospelContinuation1417.provisions15", .object), ("CBA.GospelContinuation1417.event.feeding15", .event)]⟩
theorem validated_C_CBA_GospelContinuation1417_15_satisfaction_8d84e679ae (D : Domain) (I : Interpretation D) :
    Validated I (CBA.Generated.Matthew1417Draft01.under_C_CBA_GospelContinuation1417_15_satisfaction_8d84e679ae D I) "CBA.GospelContinuation1417.15.satisfaction" sig_C_CBA_GospelContinuation1417_15_satisfaction_8d84e679ae raw_C_CBA_GospelContinuation1417_15_satisfaction_8d84e679ae :=
  ⟨rfl, _, rfl, Iff.rfl⟩

def raw_C_CBA_GospelContinuation1417_16_priorEpisodes_b3ac0fe41d : RFormula :=
  (.and (.atom "CBA.GospelContinuation1417.reportedPersonInvokesPriorEpisode" [.const "CBA.GospelContinuation1417.context16Leaven", .const "CBA.GospelContinuation1417.Jesus", .const "CBA.GospelContinuation1417.disciples", .const "CBA.GospelContinuation1417.event.feeding14", .const "CBA.GospelContinuation1417.event.leavenExchange"]) (.atom "CBA.GospelContinuation1417.reportedPersonInvokesPriorEpisode" [.const "CBA.GospelContinuation1417.context16Leaven", .const "CBA.GospelContinuation1417.Jesus", .const "CBA.GospelContinuation1417.disciples", .const "CBA.GospelContinuation1417.event.feeding15", .const "CBA.GospelContinuation1417.event.leavenExchange"]))
def sig_C_CBA_GospelContinuation1417_16_priorEpisodes_b3ac0fe41d : Sig := ⟨[("CBA.GospelContinuation1417.reportedPersonInvokesPriorEpisode", [.context, .person, .group, .event, .event])], [("CBA.GospelContinuation1417.context16Leaven", .context), ("CBA.GospelContinuation1417.Jesus", .person), ("CBA.GospelContinuation1417.disciples", .group), ("CBA.GospelContinuation1417.event.feeding14", .event), ("CBA.GospelContinuation1417.event.leavenExchange", .event), ("CBA.GospelContinuation1417.event.feeding15", .event)]⟩
theorem validated_C_CBA_GospelContinuation1417_16_priorEpisodes_b3ac0fe41d (D : Domain) (I : Interpretation D) :
    Validated I (CBA.Generated.Matthew1417Draft01.under_C_CBA_GospelContinuation1417_16_priorEpisodes_b3ac0fe41d D I) "CBA.GospelContinuation1417.16.priorEpisodes" sig_C_CBA_GospelContinuation1417_16_priorEpisodes_b3ac0fe41d raw_C_CBA_GospelContinuation1417_16_priorEpisodes_b3ac0fe41d :=
  ⟨rfl, _, rfl, Iff.rfl⟩

end CBA.Kernel.Bridges.Sample0001

#print axioms CBA.Kernel.Bridges.Sample0001.validated_C_M5_A44A_dab4e2ea8d
#print axioms CBA.Kernel.Bridges.Sample0001.validated_C_CANON_JON_3_4_warning_9c2cfc2252
#print axioms CBA.Kernel.Bridges.Sample0001.validated_C_CANON_JON_3_10_relent_4346b305b1
#print axioms CBA.Kernel.Bridges.Sample0001.validated_C_CANON_OBA_04_broughtDown_e9751ecb2a
#print axioms CBA.Kernel.Bridges.Sample0001.validated_C_CBA_Romans01_14_preferAbstain_d8bf0e16a7
#print axioms CBA.Kernel.Bridges.Sample0001.validated_C_CBA_CorinthiansFirst01_15_resurrectionConditional_0c40b13030
#print axioms CBA.Kernel.Bridges.Sample0001.validated_C_CBA_CorinthiansFirst01_15_worthlessConditional_9473384fb6
#print axioms CBA.Kernel.Bridges.Sample0001.validated_C_CBA_CorinthiansFirst01_15_futilityConditional_ce30804965
#print axioms CBA.Kernel.Bridges.Sample0001.validated_C_R21_MAT_8_2_request_692ae1758f
#print axioms CBA.Kernel.Bridges.Sample0001.validated_C_R21_MAT_8_3_willing_dd6dad1abc
#print axioms CBA.Kernel.Bridges.Sample0001.validated_C_R21_MAT_8_28_twoMen_d61a31fee3
#print axioms CBA.Kernel.Bridges.Sample0001.validated_C_R21_MAT_9_34_accusation_ae5e774d3a
#print axioms CBA.Kernel.Bridges.Sample0001.validated_C_CBA_GospelContinuation1417_14_satisfaction_ed15243aed
#print axioms CBA.Kernel.Bridges.Sample0001.validated_C_CBA_GospelContinuation1417_15_satisfaction_8d84e679ae
#print axioms CBA.Kernel.Bridges.Sample0001.validated_C_CBA_GospelContinuation1417_16_priorEpisodes_b3ac0fe41d
