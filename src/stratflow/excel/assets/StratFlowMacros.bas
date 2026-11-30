Attribute VB_Name = "StratFlowMacros"
Option Explicit
' StratFlow is implemented in Python. VBA here only invokes stable Python entry points.
' Requirements: xlwings add-in installed and desktop Excel trusted-macro setting.
' Import this module into a copy of StratFlow_Excel_Starter.xlsx saved as .xlsm.

Public Sub SF_Capabilities()
    RunPython "import stratflow.excel.addin as sf; sf.show_capabilities()"
End Sub

Public Sub SF_AnomalyDetection()
    RunPython "import stratflow.excel.addin as sf; sf.screen_anomalies()"
End Sub

Public Sub SF_GapFillPreview()
    RunPython "import stratflow.excel.addin as sf; sf.fill_gaps()"
End Sub

Public Sub SF_ResearchCompare()
    RunPython "import stratflow.excel.addin as sf; sf.research_compare()"
End Sub

Public Sub SF_ModelBacktest()
    RunPython "import stratflow.excel.addin as sf; sf.evaluation_backtest()"
End Sub

Public Sub SF_WeeklyResampling()
    RunPython "import stratflow.excel.addin as sf; sf.resample_data()"
End Sub

Public Sub SF_MarketHistory()
    RunPython "import stratflow.excel.addin as sf; sf.market_history()"
End Sub

Public Sub SF_ListStoredSeries()
    RunPython "import stratflow.excel.addin as sf; sf.list_stored_series()"
End Sub

Public Sub SF_FetchStoredSeries()
    RunPython "import stratflow.excel.addin as sf; sf.fetch_stored_series()"
End Sub

Public Sub SF_StartConstruction()
    RunPython "import stratflow.excel.addin as sf; sf.start_construction()"
End Sub

Public Sub SF_InspectConstruction()
    RunPython "import stratflow.excel.addin as sf; sf.inspect_run()"
End Sub

Public Sub SF_ListConstructionRuns()
    RunPython "import stratflow.excel.addin as sf; sf.list_construction_runs()"
End Sub

Public Sub SF_AdviseSources()
    RunPython "import stratflow.excel.addin as sf; sf.advise_sources()"
End Sub

Public Sub SF_ApproveSources()
    RunPython "import stratflow.excel.addin as sf; sf.approve_sources()"
End Sub

Public Sub SF_AttachProxy()
    RunPython "import stratflow.excel.addin as sf; sf.attach_proxy()"
End Sub

Public Sub SF_ProposeCandidate()
    RunPython "import stratflow.excel.addin as sf; sf.propose_candidate()"
End Sub

Public Sub SF_FinalDecision()
    RunPython "import stratflow.excel.addin as sf; sf.finalize_construction()"
End Sub

Public Sub SF_RunAgent()
    RunPython "import stratflow.excel.addin as sf; sf.run_agent()"
End Sub

Public Sub SF_ModelDrift()
    RunPython "import stratflow.excel.addin as sf; sf.model_drift()"
End Sub

Public Sub SF_EvaluateDetectors()
    RunPython "import stratflow.excel.addin as sf; sf.evaluate_detectors()"
End Sub

Public Sub SF_AdviseGapMethod()
    RunPython "import stratflow.excel.addin as sf; sf.advise_gap_method()"
End Sub

Public Sub SF_CompareConstruction()
    RunPython "import stratflow.excel.addin as sf; sf.compare_construction()"
End Sub

' Document Intelligence: same Python service used by dashboard and notebooks.
Public Sub SF_Documents_List()
    RunPython "import stratflow.excel.addin as sf; sf.document_list()"
End Sub

Public Sub SF_Documents_Types()
    RunPython "import stratflow.excel.addin as sf; sf.document_types()"
End Sub

Public Sub SF_Documents_Import()
    RunPython "import stratflow.excel.addin as sf; sf.document_ingest()"
End Sub

Public Sub SF_Documents_Search()
    RunPython "import stratflow.excel.addin as sf; sf.document_search()"
End Sub

Public Sub SF_Documents_Ask()
    RunPython "import stratflow.excel.addin as sf; sf.document_ask()"
End Sub

Public Sub SF_Documents_Reindex()
    RunPython "import stratflow.excel.addin as sf; sf.document_reindex()"
End Sub

Public Sub SF_Documents_UpdateSummary()
    RunPython "import stratflow.excel.addin as sf; sf.document_update_summary()"
End Sub

Public Sub SF_Documents_Delete()
    RunPython "import stratflow.excel.addin as sf; sf.document_delete()"
End Sub
