from app.ontology.classes.observacion.observacion_final import ObservacionPipeline, ObservacionConfig
from app.ontology.classes.producto_analitico.producto_uhi import ProductoUHIPipeline, ProductoUHIConfig

def main():
    base = r"C:\Users\coter\OneDrive\Escritorio\LAURA\INSUMOS\2023"
    year = 2023
    overwrite = False

   
    ObservacionPipeline(
        ObservacionConfig(base=base, year=year, overwrite=overwrite)
    ).run()

    # PRODUCTO ANALÍTICO (4–5)
    out = ProductoUHIPipeline(
        ProductoUHIConfig(
            base=base,
            year=year,
            overwrite=overwrite,
            ref_align=r"C:\Users\coter\OneDrive\Escritorio\LAURA\INSUMOS\Muestra\porcentaje_urbano_3m_ALINEADO.tif",
            upl_shp=r"C:\Users\coter\OneDrive\Escritorio\LAURA\INSUMOS\Muestra\UPL\Upl_Modificada.shp",
            tabla_destino="islas_de_calor",
            if_exists="append",
            replace_year=True,
        )
    ).run()

    print("✅ Listo:", out["rows"])
    print("📄", out["geojson_path"])

if __name__ == "__main__":
    main()
